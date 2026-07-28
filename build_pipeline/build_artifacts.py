"""
Layer 1 Asset Generation Pipeline
=================================
Processes the raw academic paper dataset, computes SPECTER embeddings,
precalculates bibliographic coupling, builds the graph topology (undirected
citation + kNN patch edges, plus a directed citation-only graph), and computes
a recursive Leiden community hierarchy (see community_hierarchy.py).

Usage:
    python build_artifacts.py [--dataset PATH] [--artifacts PATH]
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import igraph as ig
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

import loader as L
from build_pipeline.community_hierarchy import HierarchyConfig, RecursiveCommunityBuilder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("Layer1Builder")


class PipelineConfig:
    """Hyper-parameters for Layer 1 persistent artifacts."""

    HUB_CITATION_THRESHOLD: int = 150  # Ignore refs cited by >150 corpus papers (ResNet/Adam)
    TOP_K_COUPLING: int = 50           # Max coupled neighbors stored per paper
    KNN_PATCH_EDGES: int = 5           # Semantic kNN edges for citation-isolated papers
    BATCH_SIZE: int = 32

    # Community hierarchy (see community_hierarchy.py for why this replaced a
    # single flat leidenalg.find_partition(ModularityVertexPartition) call:
    # a real-data probe showed the corpus has one giant, unevenly-dense
    # component that no single global resolution value splits cleanly).
    COMMUNITY_MAX_CLUSTER_SIZE: int = 50   # UNVERIFIED against your real graph —
                                            # run once, check the leaf-size log line,
                                            # adjust before trusting this default.
    COMMUNITY_SEED: int = 42               # Reproducible community IDs across rebuilds.


class MetadataProcessor:
    """Parses the raw JSON dataset into a standardized keyed dictionary."""

    @staticmethod
    def process(dataset_path: Path) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
        logger.info("Loading raw paper dataset from: %s", dataset_path)

        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found at {dataset_path}. Pass --dataset PATH or "
                f"set CONNECTEDPAPER_DATASET."
            )

        with open(dataset_path, "r", encoding="utf-8") as f:
            raw_papers = json.load(f)

        papers_db: Dict[str, Dict[str, Any]] = {}
        paper_ids: List[str] = []
        duplicates = 0
        skipped_no_id = 0

        for p in raw_papers:
            pid: str = (p.get("paperId") or "").strip()
            if not pid:
                skipped_no_id += 1
                continue

            # A duplicated paperId previously produced more embedding rows than
            # metadata entries, silently corrupting id_to_idx for every paper
            # after the duplicate. Keep the first occurrence only.
            if pid in papers_db:
                duplicates += 1
                continue

            paper_ids.append(pid)

            clean_authors: List[str] = []
            for a in p.get("authors", []):
                if isinstance(a, dict):
                    clean_authors.append(a.get("name") or "Unknown")
                elif isinstance(a, str):
                    clean_authors.append(a)

            # Reference IDs, deduplicated: duplicates inside one paper's list
            # made the Jaccard denominator asymmetric (J(a,b) != J(b,a)).
            clean_refs: List[str] = []
            seen_refs: Set[str] = set()
            for r in p.get("references", []):
                ref_id = r.get("paperId") if isinstance(r, dict) else r
                if ref_id and isinstance(ref_id, str):
                    ref_id = ref_id.strip()
                    if ref_id and ref_id != pid and ref_id not in seen_refs:
                        seen_refs.add(ref_id)
                        clean_refs.append(ref_id)

            papers_db[pid] = {
                "paperId": pid,
                "title": (p.get("title") or "Untitled").strip(),
                "abstract": (p.get("abstract") or "").strip(),
                "authors": clean_authors,
                "year": p.get("year"),
                "venue": p.get("venue") or "",
                "citationCount": p.get("citationCount", 0),
                "domain": p.get("domain") or "General",
                "references": clean_refs,
            }

        if skipped_no_id:
            logger.warning("Skipped %d records with no paperId.", skipped_no_id)
        if duplicates:
            logger.warning("Skipped %d duplicate paperId records (kept first).", duplicates)

        logger.info("Processed %d paper metadata records.", len(papers_db))
        assert len(papers_db) == len(paper_ids) == len(set(paper_ids))
        return papers_db, paper_ids


class EmbeddingGenerator:
    """Generates 768-dim semantic representations using SPECTER."""

    def __init__(self, batch_size: int = 32):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        # Same loader as retriever.py — the index and the queries cannot diverge.
        self.model = L.load_encoder(self.device)

    def generate(self, papers_db: Dict[str, Dict[str, Any]], paper_ids: List[str]) -> np.ndarray:
        corpus_texts: List[str] = []
        for pid in paper_ids:
            p = papers_db[pid]
            # SPECTER standard input: title [SEP] abstract
            corpus_texts.append(
                f"{p['title']} [SEP] {p['abstract']}" if p["abstract"] else p["title"]
            )

        logger.info("Encoding %d paper records...", len(corpus_texts))
        embeddings = self.model.encode(
            corpus_texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,  # unit vectors => dot product is cosine
        )
        return np.asarray(embeddings, dtype=np.float32)


class BibliographicCouplingEngine:
    """Pre-computes Jaccard reference overlap across paper pairs offline."""

    @staticmethod
    def build_index(
        papers_db: Dict[str, Dict[str, Any]],
        paper_ids: List[str],
        hub_threshold: int = 150,
        top_k: int = 50,
    ) -> Dict[str, List[Dict[str, Any]]]:
        logger.info("Building inverted reference index...")
        inverted_index: Dict[str, Set[str]] = defaultdict(set)
        for pid, p in papers_db.items():
            for ref_id in p["references"]:
                inverted_index[ref_id].add(pid)

        # Drop hyper-cited hub references to keep the pair enumeration tractable.
        non_hub_refs: Set[str] = {
            ref_id for ref_id, pids in inverted_index.items() if len(pids) <= hub_threshold
        }
        logger.info(
            "Index: %d references total, %d non-hub (threshold %d).",
            len(inverted_index), len(non_hub_refs), hub_threshold,
        )

        # Score numerator and denominator over the SAME reference universe.
        # Previously `shared` counted only non-hub overlaps while the union
        # counted all references, systematically deflating every score.
        paper_nonhub: Dict[str, Set[str]] = {
            pid: {r for r in p["references"] if r in non_hub_refs}
            for pid, p in papers_db.items()
        }

        logger.info("Computing pairwise reference overlap...")
        shared_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for ref_id in non_hub_refs:
            citing = sorted(inverted_index[ref_id])
            for i in range(len(citing)):
                for j in range(i + 1, len(citing)):
                    p1, p2 = citing[i], citing[j]
                    shared_counts[p1][p2] += 1
                    shared_counts[p2][p1] += 1

        logger.info("Calculating Jaccard scores and filtering Top-%d...", top_k)
        coupling_index: Dict[str, List[Dict[str, Any]]] = {}
        for p1 in paper_ids:
            neighbors = shared_counts.get(p1)
            if not neighbors:
                continue
            len_p1 = len(paper_nonhub[p1])
            if len_p1 == 0:
                continue

            jaccard_list: List[Dict[str, Any]] = []
            for p2, shared in neighbors.items():
                union = len_p1 + len(paper_nonhub[p2]) - shared
                if union <= 0:
                    continue
                jaccard_list.append(
                    {"target": p2, "score": round(shared / union, 4), "shared": shared}
                )

            jaccard_list.sort(key=lambda x: (x["score"], x["shared"]), reverse=True)
            coupling_index[p1] = jaccard_list[:top_k]

        logger.info("Coupling index built for %d papers.", len(coupling_index))
        return coupling_index


class UnifiedGraphBuilder:
    """Builds graph topology (typed edges) and computes the community hierarchy."""

    @staticmethod
    def build_graph_and_communities(
        papers_db: Dict[str, Dict[str, Any]],
        paper_ids: List[str],
        embeddings: np.ndarray,
        knn_k: int = 5,
        community_config: HierarchyConfig | None = None,
    ) -> Tuple[ig.Graph, ig.Graph, Dict[str, str], Dict[str, Dict[str, Any]]]:
        logger.info("Constructing graph topology...")
        id_to_idx = {pid: i for i, pid in enumerate(paper_ids)}
        n = len(paper_ids)

        # ---- Directed citation graph (u -> v means "u cites v") -------------
        # Direction is the whole signal for lineage reasoning ("X builds on Y"),
        # and the undirected graph below destroys it.
        directed_edges: Set[Tuple[int, int]] = set()
        for pid, p in papers_db.items():
            u = id_to_idx[pid]
            for ref_id in p["references"]:
                v = id_to_idx.get(ref_id)
                if v is not None and u != v:
                    directed_edges.add((u, v))

        dg = ig.Graph(directed=True)
        dg.add_vertices(n)
        dg.vs["paperId"] = paper_ids
        dg.add_edges(list(directed_edges))
        logger.info("Directed citation graph: %d edges.", dg.ecount())

        # ---- Undirected graph for community detection -----------------------
        citation_edges = sorted({tuple(sorted(e)) for e in directed_edges})

        g = ig.Graph(directed=False)
        g.add_vertices(n)
        g.vs["paperId"] = paper_ids
        g.add_edges(citation_edges)
        n_citation_edges = g.ecount()
        logger.info("Added %d undirected ground-truth citation edges.", n_citation_edges)

        # ---- Patch citation-isolated nodes via semantic kNN -----------------
        knn_edges: Set[Tuple[int, int]] = set()
        isolated = [u for u in range(n) if g.degree(u) == 0]
        for u_idx in isolated:
            sims = embeddings @ embeddings[u_idx]
            sims[u_idx] = -np.inf  # exclude self explicitly rather than assuming rank 0
            top = np.argpartition(-sims, knn_k)[:knn_k]
            for v_idx in top:
                knn_edges.add(tuple(sorted((u_idx, int(v_idx)))))

        knn_edges_list = sorted(knn_edges - set(citation_edges))
        g.add_edges(knn_edges_list)
        logger.info(
            "Patched %d citation-isolated papers with %d semantic kNN edges.",
            len(isolated), len(knn_edges_list),
        )

        # Label edges by provenance. Without this, downstream code (and any LLM
        # asked to explain a connection) cannot tell a real citation from a
        # similarity guess this pipeline invented — igraph preserves insertion
        # order, so citation edges come first.
        g.es["etype"] = ["citation"] * n_citation_edges + ["knn"] * len(knn_edges_list)

        # ---- Recursive Leiden community hierarchy ----------------------------
        # Replaces the old single flat leidenalg.find_partition(...) call.
        # See community_hierarchy.py's module docstring for why: a probe on
        # this exact kind of citation graph showed no single global Leiden
        # resolution cleanly splits it (one giant, unevenly-dense component).
        # hierarchical_leiden recursively re-partitions only the pieces that
        # are still too big, using cluster SIZE rather than a hand-tuned
        # resolution schedule as the stopping condition.
        config = community_config or HierarchyConfig(
            MAX_CLUSTER_SIZE=PipelineConfig.COMMUNITY_MAX_CLUSTER_SIZE,
            RANDOM_SEED=PipelineConfig.COMMUNITY_SEED,
        )
        builder = RecursiveCommunityBuilder(config)
        hierarchy = builder.build(g, paper_ids)
        communities = builder.paper_to_leaf  # paperId -> leaf hierarchy node id (str)

        return g, dg, communities, hierarchy


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Layer 1 artifacts.")
    parser.add_argument("--dataset", type=Path, default=None, help="Raw dataset JSON path.")
    parser.add_argument("--artifacts", type=Path, default=None, help="Artifacts output dir.")
    args = parser.parse_args()

    dataset_path = args.dataset or L.default_dataset_path()
    artifacts_dir = args.artifacts or L.default_artifacts_dir()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 55)
    logger.info("  STARTING LAYER 1 PERSISTENT ARTIFACT PIPELINE")
    logger.info("  dataset:   %s", dataset_path)
    logger.info("  artifacts: %s", artifacts_dir)
    logger.info("=" * 55)

    # STEP 1: Metadata
    papers_db, paper_ids = MetadataProcessor.process(dataset_path)
    with open(artifacts_dir / L.FILE_METADATA, "w", encoding="utf-8") as f:
        json.dump(papers_db, f, indent=2)
    with open(artifacts_dir / L.FILE_EMB_IDS, "w", encoding="utf-8") as f:
        json.dump(paper_ids, f, indent=2)

    # STEP 2: SPECTER embeddings
    embedder = EmbeddingGenerator(batch_size=PipelineConfig.BATCH_SIZE)
    embeddings = embedder.generate(papers_db, paper_ids)
    np.save(artifacts_dir / L.FILE_EMBEDDINGS, embeddings)

    # STEP 3: Bibliographic coupling index
    coupling_index = BibliographicCouplingEngine.build_index(
        papers_db=papers_db,
        paper_ids=paper_ids,
        hub_threshold=PipelineConfig.HUB_CITATION_THRESHOLD,
        top_k=PipelineConfig.TOP_K_COUPLING,
    )
    with open(artifacts_dir / L.FILE_COUPLING, "w", encoding="utf-8") as f:
        json.dump(coupling_index, f, indent=2)

    # STEP 4: Graph topology + recursive community hierarchy
    graph, digraph, communities, hierarchy = UnifiedGraphBuilder.build_graph_and_communities(
        papers_db=papers_db,
        paper_ids=paper_ids,
        embeddings=embeddings,
        knn_k=PipelineConfig.KNN_PATCH_EDGES,
    )
    with open(artifacts_dir / L.FILE_GRAPH, "wb") as f:
        pickle.dump(graph, f)
    with open(artifacts_dir / L.FILE_DIGRAPH, "wb") as f:
        pickle.dump(digraph, f)
    with open(artifacts_dir / L.FILE_COMMUNITIES, "w", encoding="utf-8") as f:
        json.dump(communities, f, indent=2)
    with open(artifacts_dir / L.FILE_HIERARCHY, "w", encoding="utf-8") as f:
        json.dump(hierarchy, f, indent=2)

    logger.info("=" * 55)
    logger.info(" LAYER 1 BUILD COMPLETE — artifacts written to %s", artifacts_dir)
    logger.info(
        " Next: python -m build_pipeline.build_community_summaries  "
        "(from the repo root; requires Ollama running locally with phi4-mini "
        "pulled — no API key needed)"
    )
    logger.info("=" * 55)


if __name__ == "__main__":
    main()