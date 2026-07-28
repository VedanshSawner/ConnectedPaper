"""
CLI entry point: run one query and write a standalone HTML dashboard.

This uses the same GraphRAGRetriever as server.py, so CLI and web results are
identical for the same query. (engine_visualizer.py previously contained a
second, divergent search implementation — see README notes.)

Usage:
    python main.py "attention is all you need"
    python main.py "diffusion models for point clouds" --top-k 40 --no-open
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import math
import webbrowser
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.colors as mcolors
from matplotlib import colormaps

import loader as L
from retriever import GraphRAGRetriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CLI")

DEFAULT_OUTPUT = L.PROJECT_ROOT / "unified_dashboard.html"


def build_nodes(papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    years = [p["year"] for p in papers if p.get("year")]
    min_year, max_year = (min(years) if years else 2000), (max(years) if years else 2026)
    cmap = colormaps["GnBu"]
    norm = mcolors.Normalize(vmin=min_year - 2, vmax=max_year)
    seed_pid = papers[0]["paperId"] if papers else None

    nodes = []
    for rank, p in enumerate(papers, 1):
        is_top = p["paperId"] == seed_pid
        first_author = p["authors"][0].split()[-1] if p["authors"] else "Unknown"
        label = f"{first_author}, {p['year']}" if p.get("year") else first_author
        size = max(14, min(55, math.sqrt(max(0, p["citationCount"] or 0)) * 2.8))
        if is_top:
            size *= 1.35
        color = mcolors.to_hex(cmap(norm(p["year"] or min_year)))

        # Tooltip is rendered as HTML by vis.js, so escape the paper title.
        tooltip = (
            f"<b>[{rank}] {html.escape(p['title'])}</b><br>"
            f"Score: {p['blendedScore']} | Cosine: {p['cosineSimilarity']} | "
            f"Citations: {p['citationCount']}<br>{html.escape(p['source'])}"
        )
        nodes.append({
            "id": p["paperId"],
            "label": label,
            "shape": "dot",
            "title": tooltip,
            "size": size,
            "color": {
                "background": color,
                "border": "#800080" if is_top else color,
                "highlight": {"border": "#800080", "background": color},
            },
            "borderWidth": 4 if is_top else 1,
        })
    return nodes


def build_edges(papers: List[Dict[str, Any]], papers_db: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Directed citation edges among the result set: from -> to means 'cites'."""
    retrieved = {p["paperId"] for p in papers}
    edges = []
    for p in papers:
        pid = p["paperId"]
        for ref in papers_db.get(pid, {}).get("references", []):
            if ref in retrieved and ref != pid:
                edges.append({
                    "from": pid, "to": ref, "width": 2,
                    "color": "#505050", "arrows": "to",
                })
    return edges


def build_cards(papers: List[Dict[str, Any]]) -> str:
    cards = ""
    for rank, p in enumerate(papers, 1):
        authors = ", ".join(p["authors"][:2]) + (" et al." if len(p["authors"]) > 2 else "")
        # Every interpolated field is escaped: titles and abstracts contain
        # angle brackets and quotes often enough to break the page otherwise.
        cards += f"""
        <div class="paper-card" id="card-{html.escape(p['paperId'], quote=True)}"
             onclick="focusNode({json.dumps(p['paperId'])})">
            <div class="rank-badge">#{rank}</div>
            <div class="paper-title">{html.escape(p['title'])}</div>
            <div class="paper-meta">{html.escape(authors)} &bull; {p['year'] or 'n.d.'} &bull; {html.escape(p['venue'] or 'N/A')}</div>
            <div class="paper-stats">
                <span class="badge score">Score: {p['blendedScore']}</span>
                <span class="badge cit">Citations: {p['citationCount']}</span>
                <span class="badge comm">Community #{p['communityId']}</span>
            </div>
            <div class="paper-source">{html.escape(p['source'])}</div>
            <div class="paper-abstract">{html.escape(p['abstractSnippet'] or 'No abstract available.')}</div>
        </div>
        """
    return cards


def render_dashboard(
    query: str,
    papers: List[Dict[str, Any]],
    papers_db: Dict[str, Dict[str, Any]],
    out_path: Path,
    ) -> Path:
    nodes = build_nodes(papers)
    edges = build_edges(papers, papers_db)
    cards = build_cards(papers)
    safe_query = html.escape(query)

    out_path.write_text(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GraphRAG results: {safe_query}</title>
<script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
<style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, sans-serif; }}
    body {{ display: flex; height: 100vh; overflow: hidden; }}
    #sidebar {{ width: 38%; height: 100vh; overflow-y: auto; padding: 20px; background: #fff; border-right: 2px solid #e9ecef; }}
    .header {{ margin-bottom: 20px; border-bottom: 2px solid #6c5ce7; padding-bottom: 10px; }}
    .paper-card {{ background: #fff; border: 1px solid #dfe6e9; border-radius: 8px; padding: 14px; margin-bottom: 12px; cursor: pointer; position: relative; transition: all .2s ease; }}
    .paper-card:hover, .paper-card.active {{ border-color: #6c5ce7; background: #f9f8ff; transform: translateY(-2px); }}
    .rank-badge {{ position: absolute; top: 12px; right: 12px; background: #6c5ce7; color: #fff; padding: 2px 8px; border-radius: 12px; font-size: 11px; }}
    .paper-title {{ font-size: 14px; font-weight: 600; margin-right: 35px; color: #2d3436; line-height: 1.3; }}
    .paper-meta {{ font-size: 12px; color: #636e72; margin: 8px 0; }}
    .paper-stats {{ display: flex; gap: 6px; margin-bottom: 6px; }}
    .badge {{ font-size: 11px; padding: 3px 8px; border-radius: 4px; font-weight: 500; }}
    .badge.score {{ background: #e8f8f5; color: #117a65; }}
    .badge.cit {{ background: #ebf5fb; color: #2980b9; }}
    .badge.comm {{ background: #f4ecf7; color: #884ea0; }}
    .paper-source {{ font-size: 11px; color: #95a5a6; margin-bottom: 6px; font-style: italic; }}
    .paper-abstract {{ font-size: 12px; color: #7f8c8d; line-height: 1.4; }}
    #graph-panel {{ width: 62%; height: 100vh; }}
    #network-canvas {{ width: 100%; height: 100%; background: #fff; }}
</style>
</head>
<body>
<div id="sidebar">
    <div class="header">
        <h2>GraphRAG search results</h2>
        <p>Query: <b>{safe_query}</b> &bull; {len(papers)} papers &bull; {len(edges)} citation links</p>
    </div>
    {cards}
</div>
<div id="graph-panel"><div id="network-canvas"></div></div>
<script>
    const nodes = new vis.DataSet({json.dumps(nodes)});
    const edges = new vis.DataSet({json.dumps(edges)});
    const network = new vis.Network(
        document.getElementById('network-canvas'),
        {{ nodes, edges }},
        {{
            nodes: {{ shape: 'dot' }},
            edges: {{ arrows: {{ to: {{ scaleFactor: 0.6 }} }} }},
            physics: {{ solver: 'forceAtlas2Based',
                       forceAtlas2Based: {{ centralGravity: 0.012, springLength: 120, damping: 0.4 }} }},
            interaction: {{ hover: true }}
        }}
    );

    network.on("click", p => {{ if (p.nodes.length) highlightCard(p.nodes[0]); }});

    function focusNode(id) {{
        network.selectNodes([id]);
        network.focus(id, {{ scale: 1.2, animation: {{ duration: 500, easingFunction: 'easeInOutQuad' }} }});
        highlightCard(id);
    }}

    function highlightCard(id) {{
        document.querySelectorAll('.paper-card').forEach(c => c.classList.remove('active'));
        const card = document.getElementById('card-' + id);
        if (card) {{ card.classList.add('active'); card.scrollIntoView({{ behavior: 'smooth', block: 'nearest' }}); }}
    }}
</script>
</body>
</html>
""", encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a GraphRAG query and render a dashboard.")
    parser.add_argument("query", nargs="?", default="attention is all you need")
    parser.add_argument("--seeds", type=int, default=20, help="Vector entry points.")
    parser.add_argument("--top-k", type=int, default=30, help="Papers in the dashboard.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser.")
    args = parser.parse_args()

    artifacts = L.load_artifacts()
    retriever = GraphRAGRetriever(artifacts=artifacts)
    papers = retriever.search(query=args.query, top_k_vector=args.seeds, top_k_final=args.top_k)

    if not papers:
        logger.warning("No results for %r.", args.query)
        return

    out = render_dashboard(args.query, papers, artifacts.papers_db, args.out)
    logger.info("Dashboard written to %s", out)
    if not args.no_open:
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()