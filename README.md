# 🔬 ConnectedPaper GraphRAG: AI/CV Scientific Literature Engine

> A hybrid **GraphRAG** (Graph-augmented Retrieval Augmented Generation) research assistant and visual discovery engine built over a real citation network of 9,207 AI, Computer Vision, and Graphics papers.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![iGraph](https://img.shields.io/badge/iGraph-1.0.0-orange.svg)](https://igraph.org/)
[![SPECTER](https://img.shields.io/badge/Embeddings-allenai%2Fspecter-green.svg)](https://huggingface.co/allenai/specter)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

---

## 💡 Overview & Core Thesis

Traditional vector search RAG systems struggle with academic literature because semantic embeddings alone miss **citation topology**, **bibliographic lineage**, and **research influence**.

**ConnectedPaper GraphRAG** unifies **SPECTER scientific embeddings** with **graph topology (iGraph citation network + Leiden community partitioning)** to deliver structured, context-aware literature retrieval and interactive visual exploration.

### Why GraphRAG over Plain Vector RAG?
- **Vector RAG**: Finds papers that *sound* topically similar, but misses foundational/pivotal paper connections.
- **GraphRAG**: Combines semantic cosine similarity with 1-hop graph expansion, citations, recency, and community detection to reveal research lineage, cluster themes, and surface highly relevant papers.

---

## ✨ Key Features

- **🚀 Dual Retrieval Engine**: Combines CUDA-accelerated SPECTER vector search with graph traversal.
- **🌐 Interactive Web Visualizer**: Dynamic Vis.js network graph displaying citation connections, community colors, and node citation scaling.
- **⚡ Real-Time Character Autocomplete**: Instant search suggestions across titles, authors, and venues with zero latency.
- **🔍 1-Hop Citation Expansion**: Automatically expands top semantic entry points along real citation edges.
- **🧬 Leiden Community Detection**: Automatically partitions the paper corpus into fine-grained thematic clusters.
- **📊 Composite Scoring Algorithm**: Blends semantic similarity, log-scaled citation impact, and publication recency.
- **🔗 Bibliographic Coupling**: Pre-computes Jaccard reference overlap across non-hub papers for deep relatedness analysis.

---

## 🏗️ System Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                      OFFLINE INDEXING (build_metadata.py)              │
├──────────────────────────┬──────────────────────────┬──────────────────┤
│ Metadata Storage         │ Vector Index             │ Pre-computed Graph│
│ (papers_database.json)   │ (specter_embeddings.npy) │ (graph.pkl)      │
│ (emb_ids.json)           │                          │ (coupling_index) │
│                          │                          │ (communities)    │
└────────────┬─────────────┴────────────┬─────────────┴────────┬─────────┘
             │                          │                      │
             ▼                          ▼                      ▼
┌────────────────────────────────────────────────────────────────────────┐
│                      ARTIFACT LOADER (loader.py)                       │
└────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌────────────────────────────────────────────────────────────────────────┐
│                      GRAPH RAG ENGINE & SEARCH SERVER                  │
│                      (engine_visualizer.py / server.py)                │
├────────────────────────────────────────────────────────────────────────┤
│ • NumPy/CUDA Cosine Vector Similarity (SPECTER Embeddings)             │
│ • iGraph Adjacency List Hops (Structural Citation Expansion)           │
│ • Composite Ranking: Score = α·Sim + β·log(1+Citations) + γ·Recency    │
│ • REST API Endpoints (/api/suggest, /api/search)                       │
└────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌────────────────────────────────────────────────────────────────────────┐
│                       WEB VISUALIZATION INTERFACE                      │
│                           (web/ & vis.js)                              │
├────────────────────────────────────────────────────────────────────────┤
│ • Real-time Character Autocomplete & Search Suggestions                │
│ • Interactive Vis.js Network Graph & Highlighted Paper Cards           │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Dataset Specifications

- **Total Papers**: 9,207 research papers across 11 AI/CV domains (1899–2026).
- **Citation Edges**: 68,996 internal citation links (avg degree 7.49).
- **Connected Components**: 80.1% largest connected component; 16% isolated nodes patched via semantic $k$-NN ($k=5$).
- **Abstract Coverage**: 80.9% (textbooks and non-abstract items embedded via title alone).

---

## 🛠️ Tech Stack

- **Deep Learning / NLP**: PyTorch (CUDA), Hugging Face `SentenceTransformer` (`allenai/specter`)
- **Graph Algorithms**: `python-igraph`, `leidenalg` (Leiden Modularity Community Partitioning)
- **Math & Vector Operations**: NumPy
- **Backend Server**: Python HTTP Server (Zero-dependency REST API)
- **Frontend / Visualization**: Vanilla JavaScript ES6+, Vis.js Network, Glassmorphism Modern CSS

---

## 📁 Repository Structure

```
ConnectedPaper/
├── artifacts/                  # Precomputed vector embeddings, graph, & database
│   ├── papers_database.json    # Cleaned metadata for 9,207 papers
│   ├── specter_embeddings.npy  # 9,207 x 768 float32 SPECTER vectors
│   ├── emb_ids.json            # Mapping of matrix row indices to Paper IDs
│   ├── graph.pkl               # Serialized iGraph network topology
│   ├── communities.json        # Leiden community partition mappings
│   └── coupling_index.json     # Precomputed Bibliographic Coupling index
├── web/                        # Web visualization client
│   ├── index.html              # Modern dark-mode web application shell
│   ├── index.css               # Design system & Glassmorphism styles
│   └── app.js                  # Frontend UI, Vis.js graph engine, & API integration
├── lib/                        # Local vendor libraries (Vis.js, TomSelect)
├── build_metadata.py           # Layer 1: Data processing & artifact builder
├── loader.py                   # Centralized artifact verification & memory loader
├── engine_visualizer.py        # GraphRAGEngine composite search & static HTML builder
├── server.py                   # High-performance local search & suggestion server
├── main.py                     # CLI entry point to run queries directly
└── README.md                   # Repository documentation
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites & Environment Setup

Clone the repository and install required packages:
```bash
git clone https://github.com/YourUsername/ConnectedPaper.git
cd ConnectedPaper

pip install torch sentence-transformers python-igraph leidenalg numpy
```

### 2. Generate Artifacts (Offline Indexing)

If you wish to rebuild the vector index, graph topology, and Leiden community partitions from raw dataset:
```bash
python build_metadata.py
```
*Note: This generates all binary and JSON artifacts inside the `artifacts/` folder.*

### 3. Launch the Web Application

Start the GraphRAG HTTP search server:
```bash
python server.py
```
Open your browser and navigate to:
```
http://localhost:8000
```

### 4. Direct CLI Search (Optional)

To run a search directly from the command line and generate a standalone HTML graph visualization:
```bash
python main.py
```

---

## 🔬 GraphRAG Composite Scoring Algorithm

For any given query $q$, the ranking score $S(p)$ for paper $p$ is calculated as:

$$\text{Score}(p) = \alpha \cdot \text{Sim}(q, p) + \beta \cdot \frac{\log(1 + \text{Citations}(p))}{10} + \gamma \cdot \max\left(0, 1 - \frac{2026 - \text{Year}(p)}{25}\right)$$

Where:
- $\text{Sim}(q, p)$: Cosine similarity between query SPECTER vector and paper embedding.
- $\alpha = 0.60$: Semantic similarity weight.
- $\beta = 0.25$: Citation impact weight.
- $\gamma = 0.15$: Publication recency weight.

---

## 🛣️ Roadmap

- [x] Layer 1: SPECTER Vector Embeddings & iGraph Network Topology
- [x] Layer 1: Leiden Community Partitioning & Bibliographic Coupling Index
- [x] Layer 2: GraphRAG Search Engine with 1-Hop Citation Expansion
- [x] Layer 3: Interactive Vis.js Web Application & Real-Time Autocomplete
- [ ] Layer 4: LLM Community Summarization & Sensemaking Synthesis
- [ ] Layer 5: Automated Vector RAG vs GraphRAG Benchmark Suite

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.