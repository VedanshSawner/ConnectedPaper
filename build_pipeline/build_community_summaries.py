"""
Bottom-up LLM summarization of the recursive Leiden community hierarchy,
using a local model served by Ollama (no external API, no cost).

Reads community_hierarchy.json (built by build_artifacts.py) and
papers_database.json, and writes community_summaries.json: one summary per
hierarchy node.

Leaf nodes are summarized from their member papers' title+abstract. Every
node ABOVE a leaf is summarized from its CHILDREN'S summaries, never by
re-reading papers, so cost/time stays close to linear in hierarchy size
instead of exploding with depth.

Requires:
  1. The Ollama app installed and running (ollama.com/download) — a
     background service, NOT a Python package, not installed in any venv.
  2. The model pulled once, from any terminal (venv doesn't matter for this):
       ollama pull phi4-mini
  3. Only the lightweight client library goes in your venv:
       pip install ollama

Usage:
    python build_community_summaries.py [--artifacts PATH] [--model phi4-mini]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import ollama

import loader as L

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CommunitySummaries")

MODEL = "phi4-mini"
NUM_CTX = 4096          # phi4-mini supports up to 128K, but Ollama's runtime
                         # default is much smaller — set explicitly so a
                         # leaf's ~25-paper prompt doesn't get silently
                         # truncated by whatever the local default happens to be.
LEAF_MAX_OUTPUT_TOKENS = 300       # 2-3 sentences needs this much room
INTERNAL_MAX_OUTPUT_TOKENS = 120   # tight on purpose: acts as a hard backstop
                                    # even if the model doesn't fully obey the
                                    # "one sentence" instruction below. A real
                                    # run previously produced a mid-sentence
                                    # cutoff and 3 rambling paragraphs at 300
                                    # tokens on a large internal node (857
                                    # papers) — narrower nodes need less room
                                    # to synthesize, not more.


class SummaryConfig:
    MAX_PAPERS_PER_LEAF: int = 25    # cap tokens; sample the rest if a leaf is bigger
    MAX_CHILD_SUMMARIES: int = 20    # cap for unusually wide internal nodes
    KEY_PAPERS_PER_LEAF: int = 5     # how many representative papers to keep per leaf
    MIN_LEAF_SIZE_TO_SUMMARIZE: int = 4  # below this, a "summary" is noise (2 papers
                                          # sharing a citation isn't a research theme) —
                                          # skip it, excluded from ancestor summaries too


def _chat(prompt: str, max_output_tokens: int) -> str:
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"num_ctx": NUM_CTX, "num_predict": max_output_tokens},
    )
    return response["message"]["content"].strip()


def summarize_leaf(papers: List[Dict[str, Any]]) -> str:
    sample = papers[: SummaryConfig.MAX_PAPERS_PER_LEAF]
    listing = "\n".join(
        f"- {p['title']}: {(p.get('abstract') or '')[:300]}" for p in sample
    )
    prompt = (
        "Below are papers from one research cluster in a citation graph. "
        "Write a 2-3 sentence summary of what this cluster is about — the "
        "shared theme, method, or problem — for a researcher browsing a "
        "paper database. If these papers do NOT share a clear common "
        "theme, say so directly (e.g. \"This cluster does not share a "
        "clear common theme; it groups papers on X, Y, and Z\") rather "
        "than inventing a connection. Synthesize; do not just list the "
        "paper titles back.\n\n" + listing
    )
    return _chat(prompt, LEAF_MAX_OUTPUT_TOKENS)


def summarize_internal(child_summaries: List[str]) -> str:
    sample = child_summaries[: SummaryConfig.MAX_CHILD_SUMMARIES]
    listing = "\n".join(f"- {s}" for s in sample)
    prompt = (
        "Below are summaries of several related research sub-clusters. In "
        "ONE sentence, under 30 words, state the broader theme that "
        "unifies them, for a researcher browsing a paper database. If "
        "they do NOT share a clear unifying theme, say so directly "
        "instead of inventing one (e.g. \"These sub-clusters span "
        "distinct areas: X, Y, and Z, with no single unifying theme.\") "
        "Do not concatenate the sub-summaries — either synthesize one "
        "real theme, or state that there isn't one.\n\n" + listing
    )
    return _chat(prompt, INTERNAL_MAX_OUTPUT_TOKENS)


def check_ollama_ready(model: str) -> None:
    """Fail loudly and helpfully rather than letting the first chat() call
    raise an opaque connection error partway through a long run."""
    try:
        available = {m["model"] for m in ollama.list()["models"]}
    except Exception as exc:
        raise RuntimeError(
            "Could not reach Ollama at localhost:11434. Is the Ollama app "
            "running? (It should start automatically after installation — "
            "check for it in your system tray, or run `ollama serve`.)"
        ) from exc

    # Ollama tags carry a ":latest" suffix internally even when you pulled
    # the bare name, so check both forms before failing.
    if model not in available and f"{model}:latest" not in available:
        raise RuntimeError(
            f"Model {model!r} is not pulled yet. Run this first, from any "
            f"terminal (your venv doesn't matter for this step):\n\n"
            f"    ollama pull {model}\n"
        )
    logger.info("Ollama reachable, model %r available.", model)


def build_summaries(
    hierarchy: Dict[str, Dict[str, Any]],
    papers_db: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    summaries: Dict[str, Dict[str, Any]] = {}

    # Deepest level first, so a parent never gets processed before all of its
    # children already have a summary in `summaries`.
    ordered_ids = sorted(
        hierarchy.keys(), key=lambda nid: hierarchy[nid]["level"], reverse=True
    )

    for node_id in ordered_ids:
        node = hierarchy[node_id]

        if "member_paper_ids" in node:
            papers = [papers_db[pid] for pid in node["member_paper_ids"] if pid in papers_db]
            if not papers:
                logger.warning("Leaf %s has no resolvable papers — skipped.", node_id)
                continue
            if len(papers) < SummaryConfig.MIN_LEAF_SIZE_TO_SUMMARIZE:
                logger.info(
                    "Leaf %s has only %d papers (< %d) — skipped, excluded "
                    "from ancestor summaries.",
                    node_id, len(papers), SummaryConfig.MIN_LEAF_SIZE_TO_SUMMARIZE,
                )
                continue
            text = summarize_leaf(papers)
            key_papers = sorted(
                papers, key=lambda p: p.get("citationCount", 0) or 0, reverse=True
            )[: SummaryConfig.KEY_PAPERS_PER_LEAF]
            summaries[node_id] = {
                "summary": text,
                "key_papers": [p["paperId"] for p in key_papers],
                "paper_count": len(papers),
            }
        else:
            child_summaries = [
                summaries[c]["summary"] for c in node["children"] if c in summaries
            ]
            if not child_summaries:
                logger.warning(
                    "Internal node %s has no summarized children yet — skipped.",
                    node_id,
                )
                continue
            text = summarize_internal(child_summaries)
            summaries[node_id] = {
                "summary": text,
                "key_papers": [],
                "paper_count": sum(
                    summaries[c].get("paper_count", 0) for c in node["children"] if c in summaries
                ),
            }

        logger.info("[L%d] %-30s -> %s", node["level"], node_id, summaries[node_id]["summary"][:90])

    return summaries


def main() -> None:
    global MODEL
    parser = argparse.ArgumentParser(description="Summarize the community hierarchy with a local Ollama model.")
    parser.add_argument("--artifacts", type=Path, default=None)
    parser.add_argument("--model", default=MODEL, help="Ollama model tag to use.")
    args = parser.parse_args()

    MODEL = args.model

    check_ollama_ready(MODEL)

    adir = args.artifacts or L.default_artifacts_dir()
    hierarchy_path = adir / L.FILE_HIERARCHY
    if not hierarchy_path.exists():
        raise FileNotFoundError(
            f"{hierarchy_path} not found. Run "
            f"`python -m build_pipeline.build_artifacts` (from the repo root) first."
        )

    with open(hierarchy_path, "r", encoding="utf-8") as f:
        hierarchy = json.load(f)
    with open(adir / L.FILE_METADATA, "r", encoding="utf-8") as f:
        papers_db = json.load(f)

    logger.info("Summarizing %d hierarchy nodes using local model %r...", len(hierarchy), MODEL)
    summaries = build_summaries(hierarchy, papers_db)

    out_path = adir / L.FILE_SUMMARIES
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    logger.info("Wrote %d/%d summaries to %s", len(summaries), len(hierarchy), out_path)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        logger.error(str(exc))
        sys.exit(1)