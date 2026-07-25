import json
import logging
import math
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Set
from matplotlib import colormaps
import matplotlib.colors as mcolors
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("Step2_Engine")

class EngineConfig:
    BASE_DIR: Path = Path(r"D:\IIITV ICD\Python workplace\ConnectedPaper")
    SPECTER_MODEL: str = "sentence-transformers/allenai-specter"
    DEFAULT_OUTPUT_HTML: Path = BASE_DIR / "unified_dashboard.html"

    # Composite Ranking Weights
    ALPHA_SIM: float = 0.60
    BETA_CIT: float = 0.25
    GAMMA_REC: float = 0.15
    CURRENT_YEAR: int = 2026

     # Prevents candidate pool explosion
    MAX_GRAPH_NEIGHBORS_PER_NODE: int = 20

class GraphRAGEngine:

    def __init__(self, papers_db, embeddings, emb_ids, graph, communities):
        logger.info("⚡ Initializing GraphRAG Engine with loaded assets...")
        self.papers_db = papers_db
        self.embeddings = embeddings
        self.emb_ids = emb_ids
        self.graph = graph
        self.communities = communities
        self.id_to_idx: Dict[str, int] = {pid: i for i, pid in enumerate(self.emb_ids)}

        # CUDA GPU ACCELERATION CHECK
        if torch.cuda.is_available():
            self.device = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"🚀 CUDA Enabled! SPECTER Model loaded on GPU: {gpu_name}")
        else:
            self.device = "cpu"
            logger.warning("⚠️ PyTorch CUDA unavailable! Running on CPU (will be slower).")

        self.model = SentenceTransformer(EngineConfig.SPECTER_MODEL, device=self.device)
        logger.info("✅ Engine initialized and ready.")

    def search_and_visualize(self, query: str, top_k: int = 30, auto_open: bool = True) -> None:
        logger.info(f"Processing query on [{self.device.upper()}]: '{query}'")

        # Vector Search (GPU Inverted Query Encoder)
        q_vec = self.model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
            device=self.device,
        ).astype(np.float32)

        sims = np.dot(self.embeddings, q_vec)

        top_indices = np.argsort(sims)[::-1][:10]
        candidate_ids: Set[str] = {self.emb_ids[i] for i in top_indices}

        # Capped Graph Citation Expansion (Fast 1-Hop Lookup)
        expanded_ids: Set[str] = set()
        for pid in list(candidate_ids):
            if pid in self.id_to_idx:
                u_idx = self.id_to_idx[pid]

                neighbors = self.graph.neighbors(u_idx)[: EngineConfig.MAX_GRAPH_NEIGHBORS_PER_NODE]
                for n_idx in neighbors:
                    expanded_ids.add(self.emb_ids[n_idx])
        candidate_ids.update(expanded_ids)

        # Composite Scoring
        scored_papers = []
        for pid in candidate_ids:
            p = self.papers_db[pid]
            idx = self.id_to_idx[pid]
            sim = float(sims[idx])
            c_count = p.get("citationCount", 0)
            year = p.get("year", 2015) or 2015

            cit_score = np.log1p(max(0, c_count)) / 10.0
            rec_score = max(0.0, 1.0 - ((EngineConfig.CURRENT_YEAR - year) / 25.0))
            score = (EngineConfig.ALPHA_SIM * sim) + (EngineConfig.BETA_CIT * cit_score) + (EngineConfig.GAMMA_REC * rec_score)

            scored_papers.append({
                "paperId": pid,
                "title": p["title"],
                "authors": p["authors"],
                "year": year,
                "venue": p.get("venue", "N/A"),
                "citationCount": c_count,
                "communityId": self.communities.get(pid, -1),
                "score": round(score, 4),
                "references": p.get("references", []),
                "abstract": p.get("abstract", "")[:250] + "..." if p.get("abstract") else "No abstract available.",
            })

        scored_papers.sort(key=lambda x: x["score"], reverse=True)
        retrieved_papers = scored_papers[:top_k]

        # Generate HTML Dashboard
        self._build_html(query, retrieved_papers, auto_open)

    def _build_html(self, query: str, retrieved_papers: List[Dict[str, Any]], auto_open: bool) -> None:
        years = [p["year"] for p in retrieved_papers if p.get("year")]
        min_year, max_year = (min(years) if years else 2000), (max(years) if years else 2026)
        cmap = colormaps["GnBu"]
        norm = mcolors.Normalize(vmin=min_year - 2, vmax=max_year)

        seed_pid = retrieved_papers[0]["paperId"] if retrieved_papers else None

        nodes_js = []
        for rank, p in enumerate(retrieved_papers, 1):
            pid = p["paperId"]
            is_top_seed = (pid == seed_pid)

            first_author = p["authors"][0].split()[-1] if p["authors"] else "Unknown"
            label = f"{first_author}, {p['year']}" if p["year"] else first_author
            size = max(14, min(55, math.sqrt(p["citationCount"]) * 2.8))

            if is_top_seed:
                size *= 1.35

            hex_color = mcolors.to_hex(cmap(norm(p["year"] if p["year"] else min_year)))

            nodes_js.append({
                "id": pid,
                "label": label,
                "shape": "dot",
                "title": f"<b>[{rank}] {p['title']}</b><br>Score: {p['score']} | Citations: {p['citationCount']}",
                "size": size,
                "color": {
                    "background": hex_color,
                    "border": "#800080" if is_top_seed else hex_color,
                    "highlight": {"border": "#800080", "background": hex_color},
                },
                "borderWidth": 4 if is_top_seed else 1,
            })

        # Direct reference edges
        edges_js = []
        for i in range(len(retrieved_papers)):
            for j in range(i + 1, len(retrieved_papers)):
                p1, p2 = retrieved_papers[i], retrieved_papers[j]
                r1, r2 = set(p1["references"]), set(p2["references"])

                is_direct = (p2["paperId"] in r1) or (p1["paperId"] in r2)

                if is_direct:
                    edges_js.append({
                        "from": p1["paperId"],
                        "to": p2["paperId"],
                        "width": 2,
                        "color": "#505050",
                    })

        cards_html = ""
        for rank, p in enumerate(retrieved_papers, 1):
            authors_str = ", ".join(p["authors"][:2]) + (" et al." if len(p["authors"]) > 2 else "")
            cards_html += f"""
            <div class="paper-card" id="card-{p['paperId']}" onclick="focusNode('{p['paperId']}')">
                <div class="rank-badge">#{rank}</div>
                <div class="paper-title">{p['title']}</div>
                <div class="paper-meta">👤 {authors_str} • 📅 {p['year']} • 🏛️ {p['venue']}</div>
                <div class="paper-stats">
                    <span class="badge score">Score: {p['score']}</span>
                    <span class="badge cit">Citations: {p['citationCount']}</span>
                    <span class="badge comm">Community #{p['communityId']}</span>
                </div>
                <div class="paper-abstract">{p['abstract']}</div>
            </div>
            """

        full_html = f"""<!DOCTYPE html>
<html>
<head>
    <title>GraphRAG Engine: {query}</title>
    <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', sans-serif; }}
        body {{ display: flex; height: 100vh; overflow: hidden; }}
        #sidebar {{ width: 38%; height: 100vh; overflow-y: auto; padding: 20px; background: #ffffff; border-right: 2px solid #e9ecef; }}
        .header {{ margin-bottom: 20px; border-bottom: 2px solid #6c5ce7; padding-bottom: 10px; }}
        .paper-card {{ background: #ffffff; border: 1px solid #dfe6e9; border-radius: 8px; padding: 14px; margin-bottom: 12px; cursor: pointer; position: relative; transition: all 0.2s ease; }}
        .paper-card:hover, .paper-card.active {{ border-color: #6c5ce7; background-color: #f9f8ff; transform: translateY(-2px); }}
        .rank-badge {{ position: absolute; top: 12px; right: 12px; background: #6c5ce7; color: white; padding: 2px 8px; border-radius: 12px; font-size: 11px; }}
        .paper-title {{ font-size: 14px; font-weight: 600; margin-right: 35px; color: #2d3436; line-height: 1.3; }}
        .paper-meta {{ font-size: 12px; color: #636e72; margin: 8px 0; }}
        .paper-stats {{ display: flex; gap: 6px; margin-bottom: 8px; }}
        .badge {{ font-size: 11px; padding: 3px 8px; border-radius: 4px; font-weight: 500; }}
        .badge.score {{ background: #e8f8f5; color: #117a65; }}
        .badge.cit {{ background: #ebf5fb; color: #2980b9; }}
        .badge.comm {{ background: #f4ecf7; color: #884ea0; }}
        .paper-abstract {{ font-size: 12px; color: #7f8c8d; line-height: 1.4; }}
        #graph-panel {{ width: 62%; height: 100vh; position: relative; }}
        #network-canvas {{ width: 100%; height: 100%; background: #ffffff; }}
    </style>
</head>
<body>
    <div id="sidebar">
        <div class="header">
            <h2>🔍 GraphRAG Search Engine</h2>
            <p>Query: <b>"{query}"</b> | Retrieved: <b>{len(retrieved_papers)} papers</b></p>
        </div>
        {cards_html}
    </div>
    <div id="graph-panel"><div id="network-canvas"></div></div>
    <script type="text/javascript">
        const nodes = new vis.DataSet({json.dumps(nodes_js)});
        const edges = new vis.DataSet({json.dumps(edges_js)});
        const container = document.getElementById('network-canvas');
        
        const network = new vis.Network(container, {{ nodes: nodes, edges: edges }}, {{
            nodes: {{ shape: 'dot' }},
            physics: {{ 
                solver: 'forceAtlas2Based', 
                forceAtlas2Based: {{ centralGravity: 0.012, springLength: 120, damping: 0.4 }} 
            }},
            interaction: {{ hover: true }}
        }});

        network.on("click", function (params) {{
            if (params.nodes.length > 0) highlightCard(params.nodes[0]);
        }});

        function focusNode(nodeId) {{
            network.selectNodes([nodeId]);
            network.focus(nodeId, {{ scale: 1.2, animation: {{ duration: 500, easingFunction: 'easeInOutQuad' }} }});
            highlightCard(nodeId);
        }}

        function highlightCard(nodeId) {{
            document.querySelectorAll('.paper-card').forEach(c => c.classList.remove('active'));
            const activeCard = document.getElementById('card-' + nodeId);
            if (activeCard) {{
                activeCard.classList.add('active');
                activeCard.scrollIntoView({{ behavior: 'smooth', block: 'nearest' }});
            }}
        }}
    </script>
</body>
</html>
"""
        out_path = EngineConfig.DEFAULT_OUTPUT_HTML
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(full_html)

        logger.info(f"🎉 Dashboard saved to {out_path}")
        if auto_open:
            webbrowser.open(f"file://{out_path.resolve()}")