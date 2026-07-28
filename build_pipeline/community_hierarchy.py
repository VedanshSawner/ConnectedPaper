"""
Community hierarchy builder — recursive Leiden with a size-based stopping
rule, implemented directly on igraph + leidenalg (no graspologic).

History: an earlier version depended on graspologic.partition.hierarchical_leiden,
which implements this same algorithm. Dropped after two problems surfaced in
practice: (1) graspologic's __init__.py unconditionally imports
graspologic.align and graspologic.inference, pulling in numba, hyppo, and
torch/POT transitively — none of which hierarchical_leiden needs — causing
multi-minute first-import JIT compilation and, in a broken-torch environment,
an outright crash on import; (2) it's avoidable, since graspologic's default
behavior (use_modularity=True, size-triggered recursion) is just
leidenalg.ModularityVertexPartition re-applied to induced subgraphs whenever a
cluster exceeds max_cluster_size — leidenalg is already a direct dependency
of this project (see build_artifacts.py's original flat Leiden call).

Why recursion on size (not a resolution schedule) still solves the giant-
component problem that motivated this in the first place: a probe on the real
graph showed no single global Leiden resolution cleanly splits it (one
dominant, unevenly-dense component, confirmed across CPM resolutions from
5e-05 to 0.005). Applying ModularityVertexPartition to an INDUCED SUBGRAPH of
just that component, rather than the whole graph, generally does find finer
structure within it — modularity's resolution limit is relative to the graph
you hand it, so shrinking that graph via induction is itself what lets
recursion dig deeper. This is the standard "recursive Louvain/Leiden" trick,
not a novel technique.

Correctness note: igraph's Graph.subgraph() does NOT preserve the order of
the vertex list passed to it — verified interactively, it returns vertices
sorted by original index. Code here never relies on positional correspondence
between an induced subgraph's vertices and the list used to build it; every
vertex is identified by its "paperId" attribute instead, which travels
correctly with the vertex regardless of reordering.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List

import igraph as ig
import leidenalg

logger = logging.getLogger("CommunityHierarchy")


@dataclass
class HierarchyConfig:
    # Any cluster with membership > this is recursively re-partitioned by
    # inducing a subgraph of just its members and re-running Leiden on that
    # subgraph alone. This is what forces the giant component to break down.
    MAX_CLUSTER_SIZE: int = 50

    # Hard ceiling so a pathological subgraph (e.g. a near-clique that
    # modularity can't usefully subdivide) can't recurse forever.
    MAX_DEPTH: int = 6

    RANDOM_SEED: int = 42


class RecursiveCommunityBuilder:
    """
    Usage:
        builder = RecursiveCommunityBuilder(HierarchyConfig())
        hierarchy = builder.build(graph, paper_ids)
        # hierarchy: Dict[node_id, {"level", "parent", "children", ["member_paper_ids"]}]
        # builder.paper_to_leaf: Dict[paperId, leaf_node_id]
    """

    def __init__(self, config: HierarchyConfig | None = None):
        self.config = config or HierarchyConfig()
        self.hierarchy: Dict[str, Dict[str, Any]] = {}
        self.paper_to_leaf: Dict[str, str] = {}
        self._next_id = 0

    def build(self, graph: ig.Graph, paper_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        graph: the SAME undirected graph produced by UnifiedGraphBuilder
               (citation + kNN patch edges). Vertex indices must line up with
               paper_ids exactly as they do everywhere else in this project —
               this function assumes graph.vs[i] corresponds to paper_ids[i]
               and sets graph.vs["paperId"] accordingly if not already set.
        """
        if graph.vcount() != len(paper_ids):
            raise ValueError(
                f"graph has {graph.vcount()} vertices but paper_ids has "
                f"{len(paper_ids)} — indices would not line up."
            )
        if "paperId" not in graph.vs.attributes():
            graph.vs["paperId"] = paper_ids

        self.hierarchy = {}
        self.paper_to_leaf = {}
        self._next_id = 0

        logger.info(
            "Building recursive Leiden hierarchy (max_cluster_size=%d, max_depth=%d)...",
            self.config.MAX_CLUSTER_SIZE, self.config.MAX_DEPTH,
        )
        self._split(graph, paper_ids, level=0, parent_id=None)

        n_leaves = sum(1 for v in self.hierarchy.values() if "member_paper_ids" in v)
        max_level = max((v["level"] for v in self.hierarchy.values()), default=0)
        leaf_sizes = [len(v["member_paper_ids"]) for v in self.hierarchy.values() if "member_paper_ids" in v]
        logger.info(
            "Hierarchy built: %d nodes, %d leaves, %d levels deep, "
            "leaf sizes min=%d median=%d max=%d.",
            len(self.hierarchy), n_leaves, max_level + 1,
            min(leaf_sizes, default=0),
            sorted(leaf_sizes)[len(leaf_sizes) // 2] if leaf_sizes else 0,
            max(leaf_sizes, default=0),
        )
        if len(self.paper_to_leaf) != len(paper_ids):
            logger.warning(
                "paper_to_leaf has %d entries but there are %d papers — "
                "some papers were not assigned to a leaf. Investigate before "
                "trusting the hierarchy.",
                len(self.paper_to_leaf), len(paper_ids),
            )
        return self.hierarchy

    def _split(
        self,
        full_graph: ig.Graph,
        member_paper_ids: List[str],
        level: int,
        parent_id: str | None,
    ) -> None:
        """Induce a subgraph of member_paper_ids, partition it with Leiden,
        create one hierarchy node per resulting cluster, recurse into any
        cluster still above the size threshold."""
        id_to_idx = {pid: i for i, pid in enumerate(full_graph.vs["paperId"])}
        vertex_ids = [id_to_idx[pid] for pid in member_paper_ids]
        subgraph = full_graph.subgraph(vertex_ids)

        partition = leidenalg.find_partition(
            subgraph, leidenalg.ModularityVertexPartition, seed=self.config.RANDOM_SEED
        )

        # Group by cluster using the SUBGRAPH's own paperId attribute, not
        # positional correspondence to member_paper_ids — subgraph() does
        # not preserve input order (verified interactively).
        clusters: Dict[int, List[str]] = defaultdict(list)
        for local_idx, cluster_id in enumerate(partition.membership):
            pid = subgraph.vs[local_idx]["paperId"]
            clusters[cluster_id].append(pid)

        # If Leiden refused to split (handed back one cluster == the input),
        # treat this as terminal rather than recursing into an identical set.
        refused_to_split = len(clusters) <= 1

        for cluster_id, member_pids in clusters.items():
            node_id = f"C{self._next_id}"
            self._next_id += 1
            self.hierarchy[node_id] = {"level": level, "parent": parent_id, "children": []}
            if parent_id is not None:
                self.hierarchy[parent_id]["children"].append(node_id)

            is_terminal = (
                len(member_pids) <= self.config.MAX_CLUSTER_SIZE
                or level + 1 >= self.config.MAX_DEPTH
                or refused_to_split
            )

            if is_terminal:
                self.hierarchy[node_id]["member_paper_ids"] = member_pids
                for pid in member_pids:
                    self.paper_to_leaf[pid] = node_id
            else:
                self._split(full_graph, member_pids, level + 1, node_id)