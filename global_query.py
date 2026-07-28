"""
Map-reduce Q&A over pre-summarized content — the same mechanism serves two
different use cases:

  1. GLOBAL SEARCH (answer_global_query): whole-corpus questions ("what are
     the major themes here?"), mapping over the pre-built
     community_summaries.json at one hierarchy level. See README/roadmap
     Layer 4/5 — this is what wires that artifact into query answering.

  2. SUBGRAPH SEARCH (answer_subgraph_query): questions scoped to an ad-hoc
     set of papers — typically whatever retriever.search() / /api/search
     just returned. There is no pre-computed summary for "these particular
     22 papers a live query happened to retrieve", so this maps directly
     over their raw title+abstract instead of over hierarchy nodes. No
     community_hierarchy.json dependency at all — this works even if that
     artifact was never built.

Both share one generic map-reduce core operating on `documents: Dict[id,
text]` — a node ID -> summary text for (1), a paperId -> title+abstract for
(2). MAP batches documents and asks the LLM to extract relevant, scored
points; REDUCE pools every point and synthesizes one answer. See run_map /
run_reduce.

KNOWN RISK, unchanged from the original version: phi4-mini did not reliably
follow a much simpler instruction ("one sentence") on internal-node
summaries (see build_community_summaries.py's findings). Asking it for
strict JSON is a stricter ask. _extract_json_array() is defensive (a batch
that fails to parse is logged and skipped, never crashes the run), and
map_batch() retries ONCE with a stricter reminder on parse failure. Neither
mitigation fixes a model that fundamentally can't emit JSON — watch the
logged parse-failure rate on real runs.

Requires the same Ollama setup as build_community_summaries.py.

Usage:
    python global_query.py "what are the major research themes here?"
    python global_query.py "..." --level 0 --model phi4-mini
    python global_query.py "..." --ids C123,C456,C789   # subgraph mode
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import ollama

import loader as L

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("GlobalQuery")

MODEL = "phi4-mini"
NUM_CTX = 4096


class GlobalQueryConfig:
    LEVEL: int = 1                    # default hierarchy level for global search.
    BATCH_SIZE: int = 12              # documents per map call (summaries or papers).
    MAP_MAX_OUTPUT_TOKENS: int = 400
    REDUCE_MAX_OUTPUT_TOKENS: int = 500
    TOP_K_POINTS: int = 30
    MIN_SCORE: int = 20
    ABSTRACT_SNIPPET_CHARS: int = 300     # matches build_community_summaries.py's leaf truncation
    MAX_PAPERS_PER_SUBGRAPH_QUERY: int = 60  # sanity ceiling; a search result
                                              # is normally ~15-25 papers. This
                                              # exists so a client bug (e.g.
                                              # sending every paperId ever
                                              # seen) degrades to a clear
                                              # error, not an hours-long run.


def _chat(prompt: str, max_output_tokens: int) -> str:
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"num_ctx": NUM_CTX, "num_predict": max_output_tokens},
    )
    return response["message"]["content"].strip()


def _extract_json_array(text: str) -> List[Dict[str, Any]]:
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def _clean_points(points: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    clean = []
    for p in points:
        if isinstance(p, dict) and "point" in p and "score" in p:
            try:
                p["score"] = int(p["score"])
            except (TypeError, ValueError):
                continue
            clean.append(p)
    return clean


def check_ollama_ready(model: str) -> None:
    try:
        available = {m["model"] for m in ollama.list()["models"]}
    except Exception as exc:
        raise RuntimeError(
            "Could not reach Ollama at localhost:11434. Is the Ollama app running?"
        ) from exc
    if model not in available and f"{model}:latest" not in available:
        raise RuntimeError(f"Model {model!r} is not pulled yet. Run: ollama pull {model}")
    logger.info("Ollama reachable, model %r available.", model)


# --- document sources: hierarchy nodes (global) or raw papers (subgraph) ---

def nodes_at_level(
    hierarchy: Dict[str, Dict[str, Any]],
    summaries: Dict[str, Dict[str, Any]],
    level: int,
) -> List[str]:
    ids = [nid for nid, node in hierarchy.items() if node["level"] == level and nid in summaries]
    if not ids:
        available_levels = sorted({node["level"] for node in hierarchy.values()})
        raise ValueError(
            f"No summarized nodes at level {level}. Levels present in this "
            f"hierarchy: {available_levels}. Pick one of those with --level."
        )
    return ids


def _summary_documents(node_ids: List[str], summaries: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    return {nid: summaries[nid]["summary"] for nid in node_ids}


def _paper_documents(papers: List[Dict[str, Any]]) -> Dict[str, str]:
    """Raw title+abstract per paper, truncated the same way
    build_community_summaries.py truncates leaf members — there is no
    pre-computed summary here, so the LLM reads the paper text directly."""
    docs: Dict[str, str] = {}
    for p in papers:
        pid = p.get("paperId")
        if not pid:
            continue
        title = p.get("title") or "Untitled"
        abstract = (p.get("abstract") or "")[: GlobalQueryConfig.ABSTRACT_SNIPPET_CHARS]
        docs[pid] = f"{title}: {abstract}" if abstract else title
    return docs


# --- generic map-reduce core, shared by both use cases ---

def _build_map_prompt(query: str, doc_ids: List[str], documents: Dict[str, str], strict: bool) -> str:
    listing = "\n".join(f"[{did}] {documents[did]}" for did in doc_ids)
    base = (
        "You are answering a question by reading short descriptions, not the "
        "full underlying material. Below are several descriptions, each "
        "tagged with an ID in brackets.\n\n"
        f"Question: {query}\n\n"
        "For each description that is relevant to the question, output one "
        "JSON object with: \"doc_id\" (the bracketed ID), \"point\" (one "
        "sentence, what this description contributes to answering the "
        "question), and \"score\" (0-100 integer, how relevant/important "
        "this point is). Skip descriptions that are not relevant — do not "
        "force a point for every one. Output ONLY a JSON array, nothing "
        "else, no markdown fences, no explanation before or after.\n\n" + listing
    )
    if strict:
        base += (
            "\n\nREMINDER: your entire response must be a single raw JSON "
            "array, starting with [ and ending with ]. No prose. No ```."
        )
    return base


def map_batch(query: str, doc_ids: List[str], documents: Dict[str, str]) -> Tuple[List[Dict[str, Any]], bool]:
    """Returns (points, parse_failed)."""
    raw = _chat(_build_map_prompt(query, doc_ids, documents, strict=False), GlobalQueryConfig.MAP_MAX_OUTPUT_TOKENS)
    points = _clean_points(_extract_json_array(raw))
    if points or not raw.strip():
        return points, False

    raw_retry = _chat(_build_map_prompt(query, doc_ids, documents, strict=True), GlobalQueryConfig.MAP_MAX_OUTPUT_TOKENS)
    points_retry = _clean_points(_extract_json_array(raw_retry))
    if points_retry:
        return points_retry, False
    logger.warning("Batch failed to parse even after retry. Raw: %.200s", raw_retry or raw)
    return [], True


def run_map(query: str, doc_ids: List[str], documents: Dict[str, str]) -> List[Dict[str, Any]]:
    all_points: List[Dict[str, Any]] = []
    n_batches = (len(doc_ids) + GlobalQueryConfig.BATCH_SIZE - 1) // GlobalQueryConfig.BATCH_SIZE
    failed_batches = 0
    for i in range(0, len(doc_ids), GlobalQueryConfig.BATCH_SIZE):
        batch = doc_ids[i : i + GlobalQueryConfig.BATCH_SIZE]
        batch_num = i // GlobalQueryConfig.BATCH_SIZE + 1
        points, parse_failed = map_batch(query, batch, documents)
        failed_batches += int(parse_failed)
        logger.info("Batch %d/%d: %d points%s", batch_num, n_batches, len(points), " (PARSE FAILED)" if parse_failed else "")
        all_points.extend(points)

    if n_batches:
        logger.info(
            "Map complete: %d/%d batches failed to parse even after retry (%.0f%%).",
            failed_batches, n_batches, 100 * failed_batches / n_batches,
        )
    return all_points


def run_reduce(query: str, points: List[Dict[str, Any]]) -> str:
    if not points:
        return (
            "No relevant points were extracted for this question. Either "
            "nothing in scope actually addresses it, or the map step's JSON "
            "output failed to parse across most/all batches (check the log "
            "above) — check the log before concluding there's no answer."
        )

    kept = [p for p in points if p["score"] >= GlobalQueryConfig.MIN_SCORE]
    kept.sort(key=lambda p: p["score"], reverse=True)
    kept = kept[: GlobalQueryConfig.TOP_K_POINTS]

    listing = "\n".join(f"- ({p['score']}) {p['point']}" for p in kept)
    prompt = (
        f"Question: {query}\n\n"
        "Below are relevance-scored points gathered from several sources, "
        "each preceded by its importance score. Synthesize them into one "
        "coherent answer to the question. Do not just list the points back "
        "— write a real answer, and where points disagree or cover "
        "different sub-areas, say so rather than picking one.\n\n" + listing
    )
    return _chat(prompt, GlobalQueryConfig.REDUCE_MAX_OUTPUT_TOKENS)


# --- public entry points ---

def answer_global_query(
    query: str,
    hierarchy: Dict[str, Dict[str, Any]],
    summaries: Dict[str, Dict[str, Any]],
    level: int | None = None,
) -> str:
    """Whole-corpus question, mapped over pre-built community summaries at
    one hierarchy level. Takes already-loaded dicts — no disk IO — so
    server.py should call this with retriever.artifacts.community_hierarchy /
    .community_summaries, not re-read the JSON files per request."""
    lvl = GlobalQueryConfig.LEVEL if level is None else level
    node_ids = nodes_at_level(hierarchy, summaries, lvl)
    logger.info("Global search at level %d: %d community summaries to map over.", lvl, len(node_ids))
    documents = _summary_documents(node_ids, summaries)
    points = run_map(query, node_ids, documents)
    return run_reduce(query, points)


def answer_subgraph_query(query: str, papers: List[Dict[str, Any]]) -> str:
    """Question scoped to an ad-hoc paper set — e.g. whatever
    retriever.search() just returned. No community_hierarchy.json or
    community_summaries.json dependency; maps directly over raw
    title+abstract. Intended for the ~15-25 papers a typical search returns,
    not the whole corpus — see MAX_PAPERS_PER_SUBGRAPH_QUERY."""
    if len(papers) > GlobalQueryConfig.MAX_PAPERS_PER_SUBGRAPH_QUERY:
        raise ValueError(
            f"{len(papers)} papers given, exceeds "
            f"MAX_PAPERS_PER_SUBGRAPH_QUERY={GlobalQueryConfig.MAX_PAPERS_PER_SUBGRAPH_QUERY}. "
            f"This is meant for a search result set, not the whole corpus — "
            f"use answer_global_query for corpus-wide questions instead."
        )
    documents = _paper_documents(papers)
    if not documents:
        raise ValueError("No papers with a paperId were given.")
    logger.info("Subgraph search: %d papers to map over.", len(documents))
    doc_ids = list(documents.keys())
    points = run_map(query, doc_ids, documents)
    return run_reduce(query, points)


def global_search(query: str, artifacts_dir: Path | None = None, level: int | None = None) -> str:
    """CLI-facing wrapper for answer_global_query — loads from disk itself."""
    adir = artifacts_dir or L.default_artifacts_dir()
    with open(adir / L.FILE_HIERARCHY, "r", encoding="utf-8") as f:
        hierarchy = json.load(f)
    with open(adir / L.FILE_SUMMARIES, "r", encoding="utf-8") as f:
        summaries = json.load(f)
    return answer_global_query(query, hierarchy, summaries, level=level)


def subgraph_search(query: str, paper_ids: List[str], artifacts_dir: Path | None = None) -> str:
    """CLI-facing wrapper for answer_subgraph_query — loads papers_database.json
    itself and looks up the given IDs. For testing without a running server."""
    adir = artifacts_dir or L.default_artifacts_dir()
    with open(adir / L.FILE_METADATA, "r", encoding="utf-8") as f:
        papers_db = json.load(f)
    papers = [papers_db[pid] for pid in paper_ids if pid in papers_db]
    missing = [pid for pid in paper_ids if pid not in papers_db]
    if missing:
        logger.warning("%d of %d given paperIds not found in papers_database.json: %s",
                        len(missing), len(paper_ids), missing[:5])
    return answer_subgraph_query(query, papers)


def main() -> None:
    global MODEL
    parser = argparse.ArgumentParser(
        description="Answer a question via map-reduce, over either the whole "
                     "corpus (community summaries) or a specific paper set.",
        epilog='Examples:\n'
               '  python global_query.py "what are the major themes here?"\n'
               '  python global_query.py "..." --ids abc123,def456,ghi789',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("query", help="The question to answer, in quotes.")
    parser.add_argument("--artifacts", type=Path, default=None)
    parser.add_argument("--level", type=int, default=None, help=f"Hierarchy level for global search (default {GlobalQueryConfig.LEVEL}). Ignored with --ids.")
    parser.add_argument("--ids", default=None, help="Comma-separated paperIds -> subgraph search instead of global search.")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    MODEL = args.model
    check_ollama_ready(MODEL)

    if args.ids:
        paper_ids = [pid.strip() for pid in args.ids.split(",") if pid.strip()]
        answer = subgraph_search(args.query, paper_ids, artifacts_dir=args.artifacts)
    else:
        answer = global_search(args.query, artifacts_dir=args.artifacts, level=args.level)

    print("\n" + "=" * 90)
    print(answer)
    print("=" * 90 + "\n")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError) as exc:
        logger.error(str(exc))
        sys.exit(1)