from __future__ import annotations
import argparse
import logging
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

import loader as L

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("GraphRAGRetriever")


class RetrieverConfig:
    ALPHA_SIMILARITY: float = 0.60
    BETA_CITATIONS: float = 0.25
    GAMMA_RECENCY: float = 0.15

    CURRENT_YEAR: int = 2026
    FALLBACK_YEAR: int = 2015
    RECENCY_HORIZON_YEARS: float = 25.0

    MAX_NEIGHBORS_PER_SEED: int = 15
    MAX_CANDIDATE_POOL: int = 400

    ABSTRACT_SNIPPET_CHARS: int = 250


def _minmax(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-9:
        return np.full_like(values, 0.5)
    return (values - lo) / (hi - lo)


class GraphRAGRetriever:
    def __init__(
        self,
        artifacts: Optional[L.Artifacts] = None,
        model: Optional[SentenceTransformer] = None,
        device: Optional[str] = None,
    ):
        self.artifacts = artifacts if artifacts is not None else L.load_artifacts()
        a = self.artifacts

        self.papers_db = a.papers_db
        self.embeddings = a.embeddings
        self.emb_ids = a.emb_ids
        self.graph = a.graph
        self.digraph = a.citation_digraph
        self.communities = a.communities
        self.id_to_idx = a.id_to_idx

        self.has_etypes = "etype" in self.graph.es.attributes()
        if not self.has_etypes:
            logger.warning(
                "Graph edges are untyped — citation and kNN-patch edges cannot be "
                "distinguished. Re-run `python -m build_pipeline.build_artifacts` "
                "(from the repo root)."
            )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model if model is not None else L.load_encoder(self.device)

        self._encode_lock = threading.Lock()

        logger.info("Retriever ready (%d papers, device=%s).", len(self.papers_db), self.device)

    # encode

    def _encode_query(self, query: str) -> np.ndarray:
        with self._encode_lock:
            vec = self.model.encode(query, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vec, dtype=np.float32)

    # expansion

    def _expand(
        self, seed_ids: Sequence[str], sims: np.ndarray
    ) -> Tuple[Dict[str, int], Dict[str, str]]:

        seed_set = set(seed_ids)
        hits: Dict[str, int] = {}
        relation: Dict[str, str] = {}

        for seed_pid in seed_ids:
            u_idx = self.id_to_idx.get(seed_pid)
            if u_idx is None:
                continue

            incident = self.graph.incident(u_idx)
            neighbors: List[Tuple[float, int, str]] = []
            for e_id in incident:
                edge = self.graph.es[e_id]
                v_idx = edge.target if edge.source == u_idx else edge.source
                if v_idx == u_idx:
                    continue
                etype = edge["etype"] if self.has_etypes else "unknown"
                neighbors.append((float(sims[v_idx]), v_idx, etype))

            neighbors.sort(key=lambda t: t[0], reverse=True)

            for _, v_idx, etype in neighbors[: RetrieverConfig.MAX_NEIGHBORS_PER_SEED]:
                pid = self.emb_ids[v_idx]
                if pid in seed_set:
                    continue

                hits[pid] = hits.get(pid, 0) + 1
                if pid not in relation:
                    relation[pid] = self._describe_relation(u_idx, v_idx, etype)

        return hits, relation

    def _describe_relation(self, u_idx: int, v_idx: int, etype: str) -> str:
        if etype == "knn":
            return "semantic kNN patch edge (not a citation)"
        if etype != "citation":
            return "graph edge (type unknown)"
        if self.digraph is not None:
            if self.digraph.are_adjacent(u_idx, v_idx):
                return "cited by seed"
            if self.digraph.are_adjacent(v_idx, u_idx):
                return "cites seed"
        return "citation edge (direction unavailable)"

    # search

    def search(
        self,
        query: str,
        top_k_vector: int = 10,
        expand_hops: bool = True,
        top_k_final: int = 15,
    ) -> List[Dict[str, Any]]:
        """Query -> vector seeds -> capped graph expansion -> blended rerank."""
        logger.info("Query: %r (seeds=%d, final=%d)", query, top_k_vector, top_k_final)

        q_vec = self._encode_query(query)
        sims = self.embeddings @ q_vec

        k = min(top_k_vector, sims.size)
        seed_idx = np.argpartition(-sims, k - 1)[:k]
        seed_idx = seed_idx[np.argsort(-sims[seed_idx])]
        seed_ids = [self.emb_ids[int(i)] for i in seed_idx]

        candidates: Dict[str, Dict[str, Any]] = {
            pid: {"source": "Vector search (seed)", "seedHits": 0, "isSeed": True}
            for pid in seed_ids
        }

        if expand_hops:
            hits, relation = self._expand(seed_ids, sims)
            ranked = sorted(
                hits.items(),
                key=lambda kv: (kv[1], float(sims[self.id_to_idx[kv[0]]])),
                reverse=True,
            )
            room = max(0, RetrieverConfig.MAX_CANDIDATE_POOL - len(candidates))
            for pid, hit_count in ranked[:room]:
                candidates[pid] = {
                    "source": f"Graph expansion — {relation.get(pid, 'graph edge')}",
                    "seedHits": hit_count,
                    "isSeed": False,
                }
            logger.info(
                "Pool: %d seeds + %d expanded (%d reachable, capped at %d).",
                len(seed_ids), len(candidates) - len(seed_ids), len(hits),
                RetrieverConfig.MAX_CANDIDATE_POOL,
            )

        pool_ids = [pid for pid in candidates if pid in self.papers_db and pid in self.id_to_idx]
        if not pool_ids:
            return []

        # ---- Pool-normalized component scoring ------------------------------
        raw_sim = np.array([sims[self.id_to_idx[p]] for p in pool_ids], dtype=np.float64)
        raw_cit = np.array(
            [np.log1p(max(0, self.papers_db[p].get("citationCount", 0) or 0)) for p in pool_ids],
            dtype=np.float64,
        )
        years = np.array(
            [
                int(self.papers_db[p].get("year") or RetrieverConfig.FALLBACK_YEAR)
                for p in pool_ids
            ],
            dtype=np.float64,
        )
        raw_rec = np.clip(
            1.0
            - (RetrieverConfig.CURRENT_YEAR - years) / RetrieverConfig.RECENCY_HORIZON_YEARS,
            0.0,
            1.0,
        )

        n_sim, n_cit, n_rec = _minmax(raw_sim), _minmax(raw_cit), _minmax(raw_rec)
        blended = (
            RetrieverConfig.ALPHA_SIMILARITY * n_sim
            + RetrieverConfig.BETA_CITATIONS * n_cit
            + RetrieverConfig.GAMMA_RECENCY * n_rec
        )

        snip = RetrieverConfig.ABSTRACT_SNIPPET_CHARS
        results: List[Dict[str, Any]] = []
        for i, pid in enumerate(pool_ids):
            paper = self.papers_db[pid]
            meta = candidates[pid]
            abstract = paper.get("abstract") or ""
            results.append({
                "paperId": pid,
                "title": paper.get("title", "Untitled"),
                "authors": paper.get("authors", []),
                "year": paper.get("year"),
                "venue": paper.get("venue", ""),
                "citationCount": paper.get("citationCount", 0),
                "communityId": self.communities.get(pid, -1),
                "cosineSimilarity": round(float(raw_sim[i]), 4),
                "blendedScore": round(float(blended[i]), 4),
                "abstract": abstract,
                "abstractSnippet": (abstract[:snip] + "...") if len(abstract) > snip else abstract,
                "references": paper.get("references", []),
                "source": meta["source"],
                "seedHits": meta["seedHits"],
                "isSeed": meta["isSeed"],
                "components": {
                    "sim": round(float(n_sim[i]), 4),
                    "cit": round(float(n_cit[i]), 4),
                    "rec": round(float(n_rec[i]), 4),
                },
            })

        results.sort(key=lambda x: x["blendedScore"], reverse=True)
        return results[:top_k_final]

    # diagnostic

    def score_variance_report(self, query: str, top_k_vector: int = 20) -> Dict[str, float]:
        results = self.search(query, top_k_vector=top_k_vector, top_k_final=10_000)
        comps = {key: np.array([r["components"][key] for r in results]) for key in ("sim", "cit", "rec")}
        weights = {
            "sim": RetrieverConfig.ALPHA_SIMILARITY,
            "cit": RetrieverConfig.BETA_CITATIONS,
            "rec": RetrieverConfig.GAMMA_RECENCY,
        }
        report = {"poolSize": float(len(results))}
        for key, arr in comps.items():
            report[f"{key}_stdev"] = round(float(arr.std()), 4)
            report[f"{key}_weighted_stdev"] = round(float(weights[key] * arr.std()), 4)
        return report


def display_results(results: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 90)
    print(f"   GRAPHRAG SEARCH RESULTS (Top {len(results)})")
    print("=" * 90 + "\n")
    for rank, p in enumerate(results, 1):
        first_author = p["authors"][0] if p["authors"] else "Unknown"
        c = p["components"]
        print(f"[{rank}] {p['title']}")
        print(f"    {first_author} et al. | {p['year']} | {p['venue']}")
        print(f"    Citations: {p['citationCount']} | Community #{p['communityId']}")
        print(f"    Blended: {p['blendedScore']} | Cosine: {p['cosineSimilarity']}"
              f" | norm(sim/cit/rec): {c['sim']}/{c['cit']}/{c['rec']}")
        print(f"    Source: {p['source']}" + (f" (reached from {p['seedHits']} seeds)" if p["seedHits"] > 1 else ""))
        print(f"    Abstract: {p['abstractSnippet']}\n" + "-" * 90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a GraphRAG retrieval query.")
    parser.add_argument("query", nargs="?", default="3D point cloud generation using diffusion architectures")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--diagnose", action="store_true", help="Report per-component score spread.")
    args = parser.parse_args()

    retriever = GraphRAGRetriever()
    if args.diagnose:
        for key, value in retriever.score_variance_report(args.query).items():
            print(f"{key:>24}: {value}")
    else:
        display_results(retriever.search(args.query, top_k_vector=args.seeds, top_k_final=args.top_k))