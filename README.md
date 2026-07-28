![ConnectedPaper GraphRAG banner](./data/banner.png)

# 🔬 ConnectedPaper GraphRAG: AI/CV Scientific Literature Engine

> A hybrid **GraphRAG** (Graph-augmented Retrieval Augmented Generation) research assistant and visual discovery engine built over a real citation network of 9,207 AI, Computer Vision, and Graphics papers.

---

## 💡 Overview & Core Thesis

Traditional vector-search RAG systems struggle with academic literature because semantic embeddings alone miss **citation topology**, **bibliographic lineage**, and **research influence**.

**ConnectedPaper GraphRAG** combines **SPECTER scientific embeddings** with **graph topology** (an iGraph citation network plus recursive Leiden community partitioning) to deliver structured, context-aware literature retrieval, LLM-assisted corpus sensemaking, and interactive visual exploration.

---

## ✨ Key Features

- **Dual retrieval engine**: SPECTER vector search (CUDA if available) combined with capped 1-hop graph expansion (`retriever.py`).
- **Interactive web visualizer**: Vis.js network graph with community coloring, citation-scaled node size, and a standalone-HTML CLI mode (`main.py`) that renders identical results without the server.
- **Autocomplete**: title/author/venue substring matching over a lowercase index built at server startup (`server.py`).
- **Typed graph edges**: edges are tagged `citation` or `knn`; the retriever states plainly which kind connected a result, and never presents a kNN patch edge as a citation (`retriever.py::_describe_relation`).
- **Recursive Leiden community hierarchy**: any cluster over 50 members is re-partitioned by inducing a subgraph of just its members and re-running Leiden on that alone, up to depth 6 — because no single global resolution cleanly splits the dominant component (`community_hierarchy.py`).
- **Local LLM corpus sensemaking**: a bottom-up map-reduce summary of the hierarchy via Ollama (`phi4-mini`), used for whole-corpus "what are the major themes here?" questions and for questions scoped to a live search result set — no external API, no per-call cost (`build_community_summaries.py`, `global_query.py`).
- **Composite scoring**: blends semantic similarity, log-scaled citation count, and publication recency, min-max normalized within each query's own candidate pool — not globally (`retriever.py::RetrieverConfig`).
- **Bibliographic coupling index**: symmetric Jaccard reference overlap across non-hub papers, precomputed and persisted, but **not yet wired into ranking**.

---

## 📊 Dataset Specifications

*(as documented for the shipped corpus — not independently re-derived here)*

- **Total papers**: 9,207 across 11 AI/CV `domain` labels (1899–2026). Note: the "Diffusion Models" label is known to include a number of non-AI (physical-chemistry) papers, misclassified upstream on the substring "diffusion."
- **Citation edges (measured)**: 68,506 undirected / 68,734 directed in-corpus links (228 mutual pairs), plus 6,977 kNN patch edges — 75,483 total. Mean undirected degree 14.9 over citation edges alone, 16.4 including patches.
- **Connected components**: 80.1% in the largest connected component; ~16% citation-isolated nodes patched via semantic k-NN (k=5). These patch edges carry `etype="knn"` and are not citations.
- **Abstract coverage**: 80.9% (items without one are embedded from title alone).

---

## 🛠️ Tech Stack

- **Embeddings**: PyTorch, Hugging Face `sentence-transformers` (`allenai/specter` by default — see the encoder note below)
- **Graph algorithms**: `python-igraph`, `leidenalg` (`ModularityVertexPartition`, applied recursively)
- **LLM sensemaking**: [Ollama](https://ollama.com/) running `phi4-mini` locally
- **Math**: NumPy
- **Backend**: Python's standard-library `http.server` (`ThreadingHTTPServer`) — no web framework
- **Frontend**: vanilla JS, Vis.js Network

---

## 📁 Repository Structure

```
ConnectedPaper/
├── loader.py                     # Artifact paths, loading, consistency checks (single source of truth)
├── build_pipeline/
│   ├── __init__.py                   # required — makes build_pipeline importable as a package
│   ├── build_artifacts.py            # Offline: metadata, SPECTER embeddings, coupling index,
│   │                                  # graph topology, recursive Leiden hierarchy
│   ├── community_hierarchy.py        # RecursiveCommunityBuilder — imported by build_artifacts.py
│   └── build_community_summaries.py  # Bottom-up LLM summary per hierarchy node (needs Ollama)
├── retriever.py                  # GraphRAGRetriever: vector seeds, graph expansion, reranking
├── global_query.py               # Map-reduce Q&A: whole-corpus and ad-hoc-result-set modes
├── server.py                     # Threaded HTTP server: search, suggest, global-search, graph-query
├── main.py                       # CLI entry point + standalone HTML dashboard renderer
├── verify_encoder.py             # Confirms the configured encoder still matches the index on disk
├── artifacts/                    # Generated by the build scripts — not checked in
│   ├── papers_database.json
│   ├── specter_embeddings.npy
│   ├── emb_ids.json
│   ├── graph.pkl                 # undirected, edges tagged etype=citation|knn
│   ├── citation_digraph.pkl      # directed, citation-only (u -> v means "u cites v")
│   ├── communities.json          # paperId -> leaf hierarchy node id
│   ├── coupling_index.json       # built, not yet consumed by ranking
│   ├── community_hierarchy.json  # node_id -> {level, parent, children, [member_paper_ids]}
│   └── community_summaries.json  # node_id -> {summary, key_papers, paper_count}
├── data/
│   └── papers_dataset_with_graph.json   # raw input to build_pipeline/build_artifacts.py
├── web/                           # static client served by server.py
│   ├── index.html
│   ├── index.css
│   └── app.js
└── README.md
```

---

## 🚀 Clone & Run

```bash
git clone https://github.com/YourUsername/ConnectedPaper.git
cd ConnectedPaper

# Python dependencies
pip install torch sentence-transformers python-igraph leidenalg numpy matplotlib ollama

# Ollama (for community summaries / global search / graph-query) — install from ollama.com, then:
ollama pull phi4-mini

# 1. Build artifacts from the raw dataset — run as a module, from the repo root
python -m build_pipeline.build_artifacts --dataset /path/to/papers_dataset_with_graph.json

# 2. Generate LLM community summaries (Ollama must be running) — same reason, same flag
python -m build_pipeline.build_community_summaries

# 3. Launch the search server
python server.py
```

> **Why `-m`, not `python build_pipeline/build_artifacts.py`:** that file does `import loader as L` (root-level) and `from build_pipeline.community_hierarchy import ...` (package-qualified). Both only resolve if the repo root is on `sys.path`, which running the script by its file path does *not* give you — invoking it as a module from the repo root does. See **Known Issues**.

Then open `http://localhost:8000`.

For a one-off CLI query with a standalone HTML graph instead of the server:
```bash
python main.py "attention is all you need" --top-k 30
```

---


## ⚖️ Scoring (`retriever.py::RetrieverConfig`)

Each candidate's final score is a weighted blend, min-max normalized **within the current query's candidate pool** (not globally):

- Similarity (cosine to query): weight 0.60
- Citations (log1p-scaled): weight 0.25
- Recency (linear decay over a 25-year horizon from 2026): weight 0.15

Graph expansion is capped per seed (15 neighbors) and per query (400 total candidates), ranked by neighbor query-similarity before the cap is applied.