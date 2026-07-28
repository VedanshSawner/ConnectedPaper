"""
Artifact paths and loading — single source of truth for the whole project.

Every module imports paths from here rather than hardcoding them, so the
project runs from a fresh `git clone` on any machine. Override the artifacts
location with the CONNECTEDPAPER_ARTIFACTS environment variable, or by passing
`artifacts_dir` to load_artifacts().
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import igraph as ig
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("Loader")

PROJECT_ROOT: Path = Path(__file__).resolve().parent


def default_artifacts_dir() -> Path:
    """Artifacts location: env override, else ./artifacts next to this file."""
    env = os.environ.get("CONNECTEDPAPER_ARTIFACTS")
    return Path(env).expanduser() if env else PROJECT_ROOT / "artifacts"


def default_dataset_path() -> Path:
    """Raw dataset location for the build step: env override, else ./data/."""
    env = os.environ.get("CONNECTEDPAPER_DATASET")
    if env:
        return Path(env).expanduser()
    return PROJECT_ROOT / "data" / "papers_dataset_with_graph.json"


# Artifact filenames (relative to the artifacts dir).
FILE_METADATA = "papers_database.json"
FILE_EMBEDDINGS = "specter_embeddings.npy"
FILE_EMB_IDS = "emb_ids.json"
FILE_GRAPH = "graph.pkl"
FILE_DIGRAPH = "citation_digraph.pkl"
FILE_COMMUNITIES = "communities.json"
FILE_COUPLING = "coupling_index.json"

# Community hierarchy — produced by build_artifacts.py's RecursiveCommunityBuilder.
# FILE_COMMUNITIES above changes meaning once this is in use: it maps
# paperId -> LEAF hierarchy node id (a string like "C41"), not a flat int
# cluster id. Ancestor levels are reached by walking "parent" pointers in
# FILE_HIERARCHY from that leaf id.
FILE_HIERARCHY = "community_hierarchy.json"
# LLM-generated summaries, one per hierarchy node (leaves summarized from
# member papers, internal nodes summarized from their children's summaries).
# Produced separately by build_community_summaries.py — costs LLM calls, so
# it is never required for load_artifacts() to succeed.
FILE_SUMMARIES = "community_summaries.json"

# ---------------------------------------------------------------------------
# ENCODER — named in exactly one place so the index and every query path cannot
# drift apart.
#
# Two repos exist and they are NOT interchangeable:
#
#   allenai/specter                       ships pytorch_model.bin only (no
#                                         safetensors, no modules.json), so
#                                         sentence-transformers falls back to
#                                         its default MEAN pooling. transformers
#                                         refuses .bin files unless torch >= 2.6
#                                         (CVE-2025-32434).
#   sentence-transformers/allenai-specter ships safetensors + 1_Pooling config
#                                         with CLS pooling, which is SPECTER's
#                                         intended pooling. Loads on any torch.
#
# Different pooling => different vector space. Whichever you pick, the corpus
# and the queries must use the SAME one. Run verify_encoder.py after changing
# this to confirm the encoder still matches the index on disk.
# ---------------------------------------------------------------------------
SPECTER_MODEL: str = "allenai/specter"

# Pin a Hub revision. "refs/pr/13" on allenai/specter is the safetensors
# conversion PR — it lets that repo load without upgrading torch. None = main.
SPECTER_REVISION: Optional[str] = None

# If loading fails only because transformers refuses torch.load on torch < 2.6
# (CVE-2025-32434), retry once from the safetensors conversion revision. Same
# weights, same pooling, same vector space — so existing embeddings stay valid.
# Set False to make that failure hard instead.
SPECTER_SAFETENSORS_FALLBACK: bool = True
SPECTER_SAFETENSORS_REVISION: str = "refs/pr/13"

# Point at a local directory saved with `model.save(path)` to make startup
# offline and immune to Hub changes. Takes precedence over SPECTER_MODEL.
SPECTER_LOCAL_DIR: Optional[str] = None


def load_encoder(device: Optional[str] = None):
    """
    Load the one encoder the whole project uses. Imported lazily so that
    modules which only touch artifacts don't pay the torch import cost.
    """
    import torch
    from sentence_transformers import SentenceTransformer

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    source = SPECTER_LOCAL_DIR or SPECTER_MODEL
    kwargs = {"device": device}
    if SPECTER_LOCAL_DIR is None and SPECTER_REVISION:
        kwargs["revision"] = SPECTER_REVISION

    logger.info("Loading encoder %r on [%s]%s", source, device,
                f" @ {SPECTER_REVISION}" if kwargs.get("revision") else "")
    try:
        return SentenceTransformer(source, **kwargs)
    except ValueError as exc:
        blocked_by_torch_version = "torch" in str(exc) and "2.6" in str(exc)

        # Automatic recovery: the weights are identical, only the container
        # format differs, so this does not change the vector space.
        if (
            blocked_by_torch_version
            and SPECTER_SAFETENSORS_FALLBACK
            and SPECTER_LOCAL_DIR is None
            and "revision" not in kwargs
        ):
            logger.warning(
                "%r ships no safetensors and transformers refuses torch.load on "
                "torch < 2.6 (CVE-2025-32434). Retrying from revision %r, which "
                "is the same weights in safetensors form.",
                source, SPECTER_SAFETENSORS_REVISION,
            )
            model = SentenceTransformer(
                source, device=device, revision=SPECTER_SAFETENSORS_REVISION
            )
            logger.warning(
                "Loaded via the safetensors fallback. To make this permanent, "
                "either upgrade torch to >= 2.6 (it also patches a real RCE) or "
                "set SPECTER_REVISION = %r in loader.py. Run verify_encoder.py "
                "to confirm the encoder still matches the index.",
                SPECTER_SAFETENSORS_REVISION,
            )
            return model

        if blocked_by_torch_version:
            raise RuntimeError(
                f"Cannot load {source!r}: it ships only pytorch_model.bin, and "
                f"transformers refuses torch.load on torch < 2.6 "
                f"(CVE-2025-32434).\n\nPick one:\n"
                f"  (a) upgrade torch to >= 2.6 (also patches a real RCE), or\n"
                f"  (b) set SPECTER_REVISION = \"refs/pr/13\" in loader.py to "
                f"pull the safetensors conversion, or\n"
                f"  (c) switch SPECTER_MODEL to "
                f"\"sentence-transformers/allenai-specter\" AND re-encode the "
                f"corpus — its CLS pooling produces a different vector space, so "
                f"existing embeddings become invalid.\n\n"
                f"After any change, run: python verify_encoder.py"
            ) from exc
        raise


@dataclass
class Artifacts:
    """Everything loaded from disk, passed by injection to consumers."""

    papers_db: Dict[str, Dict[str, Any]]
    embeddings: np.ndarray
    emb_ids: List[str]
    graph: ig.Graph                      # undirected, citation + kNN edges, has es["etype"]
    communities: Dict[str, Any]          # paperId -> leaf hierarchy node id (str) if
                                          # community_hierarchy.json exists, else legacy
                                          # flat int cluster id
    citation_digraph: Optional[ig.Graph] = None   # directed, citation edges only
    coupling_index: Optional[Dict[str, List[Dict[str, Any]]]] = None
    community_hierarchy: Optional[Dict[str, Dict[str, Any]]] = None   # node_id -> {level, parent, children, [member_paper_ids]}
    community_summaries: Optional[Dict[str, Dict[str, Any]]] = None   # node_id -> {summary, key_papers, paper_count}
    artifacts_dir: Optional[Path] = None

    @property
    def id_to_idx(self) -> Dict[str, int]:
        if not hasattr(self, "_id_to_idx"):
            self._id_to_idx = {pid: i for i, pid in enumerate(self.emb_ids)}
        return self._id_to_idx


def load_artifacts(artifacts_dir: Optional[Path] = None) -> Artifacts:
    """
    Verify and load all persistent artifacts.

    Raises FileNotFoundError if a required artifact is missing, and ValueError
    if the artifacts are mutually inconsistent (which would otherwise surface
    much later as silently wrong search results).
    """
    adir = Path(artifacts_dir) if artifacts_dir else default_artifacts_dir()
    logger.info("Loading artifacts from: %s", adir)

    required = [FILE_METADATA, FILE_EMBEDDINGS, FILE_EMB_IDS, FILE_GRAPH, FILE_COMMUNITIES]
    missing = [name for name in required if not (adir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required artifacts in '{adir}':\n"
            + "\n".join(f" - {name}" for name in missing)
            + "\n\nRun `python -m build_pipeline.build_artifacts` (from the repo "
              "root) to generate them, or set CONNECTEDPAPER_ARTIFACTS to the "
              "correct directory."
        )

    with open(adir / FILE_METADATA, "r", encoding="utf-8") as f:
        papers_db = json.load(f)

    embeddings = np.load(adir / FILE_EMBEDDINGS)

    with open(adir / FILE_EMB_IDS, "r", encoding="utf-8") as f:
        emb_ids = json.load(f)

    with open(adir / FILE_GRAPH, "rb") as f:
        graph = pickle.load(f)

    with open(adir / FILE_COMMUNITIES, "r", encoding="utf-8") as f:
        communities = json.load(f)

    # Optional artifacts — absent if the build predates them.
    citation_digraph = None
    if (adir / FILE_DIGRAPH).exists():
        with open(adir / FILE_DIGRAPH, "rb") as f:
            citation_digraph = pickle.load(f)
    else:
        logger.warning(
            "%s not found — direction-aware provenance disabled. Re-run "
            "build_artifacts.py to enable it.", FILE_DIGRAPH
        )

    coupling_index = None
    if (adir / FILE_COUPLING).exists():
        with open(adir / FILE_COUPLING, "r", encoding="utf-8") as f:
            coupling_index = json.load(f)

    community_hierarchy = None
    if (adir / FILE_HIERARCHY).exists():
        with open(adir / FILE_HIERARCHY, "r", encoding="utf-8") as f:
            community_hierarchy = json.load(f)
    else:
        logger.info(
            "%s not found — multi-level community hierarchy unavailable "
            "(communities.json is being read as flat legacy IDs). Re-run "
            "build_artifacts.py to enable it.", FILE_HIERARCHY
        )

    community_summaries = None
    if (adir / FILE_SUMMARIES).exists():
        with open(adir / FILE_SUMMARIES, "r", encoding="utf-8") as f:
            community_summaries = json.load(f)
    elif community_hierarchy is not None:
        logger.info(
            "%s not found — hierarchy exists but has no LLM summaries yet. "
            "Run build_community_summaries.py to generate them.", FILE_SUMMARIES
        )

    _validate(papers_db, embeddings, emb_ids, graph, citation_digraph)

    knn_edges = 0
    if "etype" in graph.es.attributes():
        knn_edges = sum(1 for t in graph.es["etype"] if t == "knn")
    logger.info(
        "Loaded %d papers | %d x %d embeddings | %d nodes, %d edges (%d kNN patch) "
        "| hierarchy=%s | summaries=%s",
        len(papers_db), embeddings.shape[0], embeddings.shape[1],
        graph.vcount(), graph.ecount(), knn_edges,
        f"{len(community_hierarchy)} nodes" if community_hierarchy else "none",
        f"{len(community_summaries)} nodes" if community_summaries else "none",
    )
    return Artifacts(
        papers_db=papers_db,
        embeddings=embeddings,
        emb_ids=emb_ids,
        graph=graph,
        communities=communities,
        citation_digraph=citation_digraph,
        coupling_index=coupling_index,
        community_hierarchy=community_hierarchy,
        community_summaries=community_summaries,
        artifacts_dir=adir,
    )


def _validate(papers_db, embeddings, emb_ids, graph, digraph) -> None:
    """Fail loudly on inconsistencies that would corrupt every ranking."""
    problems: List[str] = []

    if len(emb_ids) != len(set(emb_ids)):
        dupes = len(emb_ids) - len(set(emb_ids))
        problems.append(
            f"emb_ids contains {dupes} duplicate paperId(s); id_to_idx would be "
            f"corrupted and rows would be misattributed."
        )
    if embeddings.shape[0] != len(emb_ids):
        problems.append(
            f"embedding row count ({embeddings.shape[0]}) != len(emb_ids) "
            f"({len(emb_ids)}); every vector lookup would be off by an offset."
        )
    if len(papers_db) != len(emb_ids):
        problems.append(
            f"papers_db has {len(papers_db)} entries but emb_ids has {len(emb_ids)}."
        )
    missing_meta = [pid for pid in emb_ids[:1000] if pid not in papers_db]
    if missing_meta:
        problems.append(
            f"{len(missing_meta)} of the first 1000 emb_ids have no metadata entry."
        )
    if graph.vcount() != len(emb_ids):
        problems.append(
            f"graph has {graph.vcount()} vertices but emb_ids has {len(emb_ids)}; "
            f"graph indices do not map to embedding rows."
        )
    if digraph is not None and digraph.vcount() != len(emb_ids):
        problems.append(
            f"citation_digraph has {digraph.vcount()} vertices but emb_ids has "
            f"{len(emb_ids)}."
        )

    if problems:
        raise ValueError(
            "Artifacts are inconsistent — rebuild required:\n"
            + "\n".join(f" - {p}" for p in problems)
        )


if __name__ == "__main__":
    load_artifacts()