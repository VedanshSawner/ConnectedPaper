"""
Layer 1 Asset Generation Pipeline
=================================
Processes raw academic paper dataset, computes SPECTER embeddings,
precalculates bibliographic coupling, builds unified graph topology,
and calculates Leiden community partitions.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
import igraph as ig
import leidenalg
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("Layer1Builder")

class PipelineConfig:
    """Paths and hyper-parameters for Layer 1 persistent artifacts."""

    BASE_DIR: Path = Path(r"D:\IIITV ICD\Python workplace\ConnectedPaper")
    DATASET_PATH: Path = Path(r"D:\IIITV ICD\Dataset\Paper_dataset\papers_dataset_with_graph.json")
    ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"

    # Persistent Artifact Output Files
    OUT_METADATA: Path = ARTIFACTS_DIR / "papers_database.json"
    OUT_EMBEDDINGS: Path = ARTIFACTS_DIR / "specter_embeddings.npy"
    OUT_EMB_IDS: Path = ARTIFACTS_DIR / "emb_ids.json"
    OUT_COUPLING: Path = ARTIFACTS_DIR / "coupling_index.json"
    OUT_GRAPH: Path = ARTIFACTS_DIR / "graph.pkl"
    OUT_COMMUNITIES: Path = ARTIFACTS_DIR / "communities.json"

    # Hyperparameters
    HUB_CITATION_THRESHOLD: int = 150  # Skip refs cited by >150 papers (e.g., ResNet/Adam)
    TOP_K_COUPLING: int = 50          # Max coupled neighbors stored per paper
    KNN_PATCH_EDGES: int = 5           # Semantic k-NN edges for citation-isolated papers
    SPECTER_MODEL: str = "allenai/specter"
    BATCH_SIZE: int = 32

    @classmethod
    def ensure_directories(cls) -> None:
        """Create target artifacts folder if missing."""
        cls.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

class MetadataProcessor:
    """Parses raw JSON dataset into standardized key-value dictionary."""

    @staticmethod
    def process(dataset_path: Path) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
        logger.info(f"Loading raw paper dataset from: {dataset_path}")
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset file not found at {dataset_path}")

        with open(dataset_path, "r", encoding="utf-8") as f:
            raw_papers = json.load(f)

        papers_db: Dict[str, Dict[str, Any]] = {}
        paper_ids: List[str] = []

        for p in raw_papers:
            pid: str = p.get("paperId", "").strip()
            if not pid:
                continue

            paper_ids.append(pid)

            # 1. Clean Authors list
            authors = p.get("authors", [])
            clean_authors: List[str] = []
            for a in authors:
                if isinstance(a, dict):
                    clean_authors.append(a.get("name", "Unknown"))
                elif isinstance(a, str):
                    clean_authors.append(a)

            # 2. Extract Reference Paper IDs safely
            raw_refs = p.get("references", [])
            clean_refs: List[str] = []
            for r in raw_refs:
                ref_id = r.get("paperId") if isinstance(r, dict) else r
                if ref_id and isinstance(ref_id, str):
                    clean_refs.append(ref_id.strip())

            # 3. Store standardized paper object
            papers_db[pid] = {
                "paperId": pid,
                "title": p.get("title", "Untitled").strip(),
                "abstract": p.get("abstract", "").strip() if p.get("abstract") else "",
                "authors": clean_authors,
                "year": p.get("year"),
                "venue": p.get("venue", ""),
                "citationCount": p.get("citationCount", 0),
                "domain": p.get("domain", "General"),
                "references": clean_refs,
            }

        logger.info(f"Processed {len(papers_db)} paper metadata records.")
        return papers_db, paper_ids

class EmbeddingGenerator:
    """Generates 768-dim semantic representations using SPECTER transformer."""

    def __init__(self, model_name: str, batch_size: int = 32):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        logger.info(f"Loading SentenceTransformer '{model_name}' on [{self.device}]...")
        self.model = SentenceTransformer(model_name, device=self.device)

    def generate(self, papers_db: Dict[str, Dict[str, Any]], paper_ids: List[str]) -> np.ndarray:
        corpus_texts: List[str] = []

        for pid in paper_ids:
            p = papers_db[pid]
            title = p["title"]
            abstract = p["abstract"]
            
            # SPECTER Standard Input Format: Title + [SEP] + Abstract
            text = f"{title} [SEP] {abstract}" if abstract else title
            corpus_texts.append(text)

        logger.info(f"Encoding {len(corpus_texts)} paper records...")
        embeddings = self.model.encode(
            corpus_texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,  # Normalized vectors allow dot product cosine distance
        )
        return embeddings.astype(np.float32)

class BibliographicCouplingEngine:
    """Pre-computes Jaccard reference overlap across all paper pairs offline."""

    @staticmethod
    def build_index(
        papers_db: Dict[str, Dict[str, Any]],
        paper_ids: List[str],
        hub_threshold: int = 150,
        top_k: int = 50,
    ) -> Dict[str, List[Dict[str, Any]]]:
        logger.info("Building inverted reference index...")
        inverted_index: Dict[str, Set[str]] = {}

        for pid, p in papers_db.items():
            for ref_id in p["references"]:
                inverted_index.setdefault(ref_id, set()).add(pid)

        # Filter out hyper-cited hub references to prevent memory explosion
        filtered_index = {
            ref_id: pids
            for ref_id, pids in inverted_index.items()
            if len(pids) <= hub_threshold
        }
        logger.info(f"Index created with {len(filtered_index)} non-hub references.")

        coupling_scores: Dict[str, Dict[str, int]] = {pid: {} for pid in paper_ids}

        logger.info("Computing pairwise reference overlap...")
        for ref_id, citing_pids in filtered_index.items():
            citing_list = list(citing_pids)
            n = len(citing_list)
            for i in range(n):
                for j in range(i + 1, n):
                    p1, p2 = citing_list[i], citing_list[j]
                    coupling_scores[p1][p2] = coupling_scores[p1].get(p2, 0) + 1
                    coupling_scores[p2][p1] = coupling_scores[p2].get(p1, 0) + 1

        logger.info("Calculating Jaccard scores and filtering Top-K...")
        coupling_index: Dict[str, List[Dict[str, Any]]] = {}

        for p1, neighbors in coupling_scores.items():
            refs_p1 = set(papers_db[p1]["references"])
            len_p1 = len(refs_p1)
            if len_p1 == 0:
                continue

            jaccard_list: List[Dict[str, Any]] = []
            for p2, shared_count in neighbors.items():
                len_p2 = len(papers_db[p2]["references"])
                union_count = len_p1 + len_p2 - shared_count
                jaccard = shared_count / union_count if union_count > 0 else 0.0
                jaccard_list.append({"target": p2, "score": round(jaccard, 4)})

            jaccard_list.sort(key=lambda x: x["score"], reverse=True)
            coupling_index[p1] = jaccard_list[:top_k]

        return coupling_index

class UnifiedGraphBuilder:
    """Builds iGraph topology (Citations + k-NN Patching) & calculates Leiden clusters."""

    @staticmethod
    def build_graph_and_communities(
        papers_db: Dict[str, Dict[str, Any]],
        paper_ids: List[str],
        embeddings: np.ndarray,
        knn_k: int = 5,
    ) -> Tuple[ig.Graph, Dict[str, int]]:
        logger.info("Constructing iGraph network...")
        id_to_idx = {pid: i for i, pid in enumerate(paper_ids)}

        g = ig.Graph(directed=False)
        g.add_vertices(len(paper_ids))
        g.vs["paperId"] = paper_ids

        edges_to_add: Set[Tuple[int, int]] = set()

        # 1. Ground truth citation edges
        for pid, p in papers_db.items():
            u = id_to_idx[pid]
            for ref_id in p["references"]:
                if ref_id in id_to_idx:
                    v = id_to_idx[ref_id]
                    if u != v:
                        edges_to_add.add(tuple(sorted((u, v))))

        g.add_edges(list(edges_to_add))
        logger.info(f"Added {g.ecount()} ground-truth citation edges.")

        # 2. Patch isolated nodes via semantic k-NN
        knn_edges: Set[Tuple[int, int]] = set()
        isolated_count = 0
        
        for u_idx in range(len(paper_ids)):
            if g.degree(u_idx) == 0:
                isolated_count += 1
                vec_u = embeddings[u_idx]
                sims = np.dot(embeddings, vec_u)  # Fast dot product on normalized vectors
                top_k_indices = np.argsort(sims)[::-1][1 : knn_k + 1]
                for v_idx in top_k_indices:
                    knn_edges.add(tuple(sorted((u_idx, int(v_idx)))))

        logger.info(f"Patched {isolated_count} isolated papers using {len(knn_edges)} semantic k-NN edges.")
        g.add_edges(list(knn_edges))

        # 3. Leiden Community Detection
        logger.info("Computing Leiden Community Detection...")
        partition = leidenalg.find_partition(g, leidenalg.ModularityVertexPartition)
        communities = {
            g.vs[i]["paperId"]: int(cluster_id)
            for i, cluster_id in enumerate(partition.membership)
        }

        return g, communities

def main() -> None:
    logger.info("==================================================")
    logger.info("  STARTING LAYER 1 PERSISTENT ARTIFACT PIPELINE  ")
    logger.info("==================================================")
    
    PipelineConfig.ensure_directories()

    # STEP 1: Process Metadata
    papers_db, paper_ids = MetadataProcessor.process(PipelineConfig.DATASET_PATH)
    
    with open(PipelineConfig.OUT_METADATA, "w", encoding="utf-8") as f:
        json.dump(papers_db, f, indent=2)
    with open(PipelineConfig.OUT_EMB_IDS, "w", encoding="utf-8") as f:
        json.dump(paper_ids, f, indent=2)

    # STEP 2: Generate SPECTER Embeddings
    embedder = EmbeddingGenerator(
        model_name=PipelineConfig.SPECTER_MODEL,
        batch_size=PipelineConfig.BATCH_SIZE,
    )
    embeddings = embedder.generate(papers_db, paper_ids)
    np.save(PipelineConfig.OUT_EMBEDDINGS, embeddings)

    # STEP 3: Bibliographic Coupling Index
    coupling_index = BibliographicCouplingEngine.build_index(
        papers_db=papers_db,
        paper_ids=paper_ids,
        hub_threshold=PipelineConfig.HUB_CITATION_THRESHOLD,
        top_k=PipelineConfig.TOP_K_COUPLING,
    )
    with open(PipelineConfig.OUT_COUPLING, "w", encoding="utf-8") as f:
        json.dump(coupling_index, f, indent=2)

    # STEP 4: Unified Graph & Leiden Communities
    graph, communities = UnifiedGraphBuilder.build_graph_and_communities(
        papers_db=papers_db,
        paper_ids=paper_ids,
        embeddings=embeddings,
        knn_k=PipelineConfig.KNN_PATCH_EDGES,
    )

    with open(PipelineConfig.OUT_GRAPH, "wb") as f:
        pickle.dump(graph, f)
    with open(PipelineConfig.OUT_COMMUNITIES, "w", encoding="utf-8") as f:
        json.dump(communities, f, indent=2)

    logger.info("==================================================")
    logger.info(" 🎉 LAYER 1 BUILD COMPLETE! All files saved to artifacts/.")
    logger.info("==================================================")


if __name__ == "__main__":
    main()