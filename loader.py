import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple
import igraph as ig
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("Step1_Loader")


class ArtifactPaths:
    """Configurable directory paths for pre-generated artifacts."""
    
    ARTIFACTS_DIR: Path = Path(r"D:\IIITV ICD\Python workplace\ConnectedPaper\artifacts")

    PATH_METADATA: Path = ARTIFACTS_DIR / "papers_database.json"
    PATH_EMBEDDINGS: Path = ARTIFACTS_DIR / "specter_embeddings.npy"
    PATH_EMB_IDS: Path = ARTIFACTS_DIR / "emb_ids.json"
    PATH_GRAPH: Path = ARTIFACTS_DIR / "graph.pkl"
    PATH_COMMUNITIES: Path = ARTIFACTS_DIR / "communities.json"


def load_artifacts(custom_dir: Path = None) -> Tuple[Dict[str, Any], np.ndarray, List[str], ig.Graph, Dict[str, int]]:
    """
    Verifies and loads all persistent artifacts from the specified directory.
    Raises FileNotFoundError if any required file is missing.
    """
    artifacts_dir = custom_dir if custom_dir else ArtifactPaths.ARTIFACTS_DIR
    logger.info(f"📂 Loading pre-existing artifacts from: {artifacts_dir}")

    required_files = [
        ArtifactPaths.PATH_METADATA,
        ArtifactPaths.PATH_EMBEDDINGS,
        ArtifactPaths.PATH_EMB_IDS,
        ArtifactPaths.PATH_GRAPH,
        ArtifactPaths.PATH_COMMUNITIES,
    ]

    missing_files = [f.name for f in required_files if not f.exists()]
    if missing_files:
        raise FileNotFoundError(
            f"Cannot load artifacts! The following files are missing in '{artifacts_dir}':\n"
            + "\n".join(f" - {f}" for f in missing_files)
        )

    # Load Metadata
    with open(ArtifactPaths.PATH_METADATA, "r", encoding="utf-8") as f:
        papers_db = json.load(f)

    # Load Embeddings & ID Maps
    embeddings = np.load(ArtifactPaths.PATH_EMBEDDINGS)
    with open(ArtifactPaths.PATH_EMB_IDS, "r", encoding="utf-8") as f:
        emb_ids = json.load(f)

    # Load Graph Topology
    with open(ArtifactPaths.PATH_GRAPH, "rb") as f:
        graph = pickle.load(f)

    # Load Communities
    with open(ArtifactPaths.PATH_COMMUNITIES, "r", encoding="utf-8") as f:
        communities = json.load(f)

    logger.info(f"✅ Successfully loaded artifacts ({len(papers_db)} papers, {graph.vcount()} nodes).")
    return papers_db, embeddings, emb_ids, graph, communities

if __name__ == "__main__":
    load_artifacts()