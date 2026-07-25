from loader import load_artifacts
from engine_visualizer import GraphRAGEngine

def main():
    print("==================================================")
    print("  GRAPHRAG SCIENTIFIC LITERATURE ENGINE PIPELINE  ")
    print("==================================================")

    # Load pre-generated artifacts from disk
    papers_db, embeddings, emb_ids, graph, communities = load_artifacts()

    # Initialize GraphRAG Engine with loaded assets
    engine = GraphRAGEngine(
        papers_db=papers_db,
        embeddings=embeddings,
        emb_ids=emb_ids,
        graph=graph,
        communities=communities,
    )

    # Execute Search Query
    user_query = "All you need is Attention"
    engine.search_and_visualize(query=user_query, top_k=30, auto_open=True)


if __name__ == "__main__":
    main()