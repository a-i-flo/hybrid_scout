import os
from settings import INDEX_NAME, BEDROCK_REGION, BEDROCK_MODEL_ID, OPENSEARCH_REGION, OPENSEARCH_HOST  # noqa: F401
from engine import (
    BedrockEmbeddingProvider,
    OpenSearchVectorStore,
    OpenSearchKeywordStore,
    HybridSearchEngine,
)
from settings import (
    FILE_DIR
)
from ingestion_pipeline import (
    get_opensearch_client, 
    get_bedrock_client, 
    ingest_pdf)



def build_engine() -> HybridSearchEngine:
    os_client = get_opensearch_client()
    bedrock_client = get_bedrock_client()
    embedder = BedrockEmbeddingProvider(bedrock_client, BEDROCK_MODEL_ID)

    vector_store = OpenSearchVectorStore(os_client, INDEX_NAME)
    keyword_store = OpenSearchKeywordStore(os_client, INDEX_NAME)

    return HybridSearchEngine(vector_store, keyword_store, embedder)


if __name__ == "__main__":
    target = os.path.join(FILE_DIR, "Data_feminism_Chapter1.pdf")
    ingest_pdf(target)
    engine = build_engine()
    query = "Power and the Matrix of Domination"
    results = engine.search(query, k=5, semantic_weight=0.5)

    for r in results:
        md = r.chunk.metadata
        print(
            f"score={r.score:.3f} "
            f"(sem={r.semantic_score}, kw={r.keyword_score}) "
            f"source={md.source} page={md.page} chunk_id={md.chunk_id}"
        )
        print(r.chunk.content[:600].replace("\n", " "))
        print("-" * 80)
