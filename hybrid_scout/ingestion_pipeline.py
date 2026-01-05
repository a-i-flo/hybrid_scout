import os
from hashlib import md5
from typing import List

import boto3
from pypdf import PdfReader
from opensearchpy import OpenSearch, RequestsHttpConnection 

from settings import (
    FILE_DIR,
    BEDROCK_REGION,
    BEDROCK_MODEL_ID,
    EMBEDDING_DIM,
    OPENSEARCH_REGION,
    OPENSEARCH_HOST,
    INDEX_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

from engine import (
    ChunkMetadata,
    DocumentChunk,
    BedrockEmbeddingProvider,
    OpenSearchVectorStore,
    OpenSearchKeywordStore,
    HybridSearchEngine,
)


OPENSEARCH_ADMIN_PASSWORD = os.getenv("OPENSEARCH_ADMIN_PASSWORD")


def get_bedrock_client(profile: str = None):
    session = boto3.Session(profile_name=profile)
    return session.client("bedrock-runtime", region_name=BEDROCK_REGION)


def get_opensearch_client() -> OpenSearch:
    """
    Connect to OpenSearch.

    - If OPENSEARCH_HOST is localhost/127.0.0.1, use basic auth (admin + password) over HTTPS on 9200.
    - Otherwise, assume AWS-managed OpenSearch and use SigV4 (AWS4Auth).
    """
    if OPENSEARCH_HOST in ("localhost", "127.0.0.1"):
        if not OPENSEARCH_ADMIN_PASSWORD:
            raise SystemExit("OPENSEARCH_ADMIN_PASSWORD is not set in the environment")

        client = OpenSearch(
            hosts=[{"host": OPENSEARCH_HOST, "port": 9200}],
            http_auth=("admin", OPENSEARCH_ADMIN_PASSWORD),
            use_ssl=True,
            verify_certs=False,   # fine for local dev/self-signed certs
            ssl_show_warn=False,
            connection_class=RequestsHttpConnection,
        )
    else:
        # AWS-managed domain: use SigV4
        session = boto3.Session()
        credentials = session.get_credentials()
        if not credentials:
            raise SystemExit("No AWS credentials available for OpenSearch (SigV4)")

        from opensearchpy.aws4auth import AWS4Auth  # type: ignore

        auth = AWS4Auth(
            credentials.access_key,
            credentials.secret_key,
            OPENSEARCH_REGION,
            "es",
            session_token=credentials.token,
        )
        client = OpenSearch(
            hosts=[{"host": OPENSEARCH_HOST, "port": 443}],
            http_auth=auth,
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
        )

    if not client.ping():
        raise SystemExit(f"Could not ping OpenSearch at {OPENSEARCH_HOST}")
    return client



def create_index_if_needed(os_client: OpenSearch) -> None:
    """
    Ensure the target index exists with the correct knn_vector mapping.
    """
    print(f"[debug] Checking if index '{INDEX_NAME}' exists...")
    try:
        exists = os_client.indices.exists(index=INDEX_NAME)
    except Exception as e:
        print(f"[error] indices.exists failed: {e}")
        raise

    if exists:
        print("[debug] Index exists; not creating.")
        return

    print("[debug] Creating index with knn_vector mapping...")
    body = {
        "settings": {
            "index": {
                "knn": True
            }
        },
        "mappings": {
            "properties": {
                "content": {"type": "text"},
                "source": {"type": "keyword"},
                "chunk_id": {"type": "keyword"},
                "page": {"type": "integer"},
                "url": {"type": "keyword"},
                "vector": {
                    "type": "knn_vector",
                    "dimension": EMBEDDING_DIM,
                },
            }
        },
    }

    try:
        os_client.indices.create(index=INDEX_NAME, body=body)
    except Exception as e:
        print(f"[error] Failed to create index: {e}")
        raise

    print(f"[debug] Created index '{INDEX_NAME}'")



def read_pdf_text(path: str) -> str:
    """
    Read all text from a PDF file using pypdf.
    """
    reader = PdfReader(path)
    texts: List[str] = []
    for page in reader.pages:
        t = page.extract_text() or ""
        if t:
            texts.append(t)
    return "\n".join(texts)


def chunk_text(text: str, size: int, overlap: int) -> List[str]:
    """
    Naive sliding-window chunking over characters.

    - size: max characters per chunk
    - overlap: characters of overlap between adjacent chunks
    """
    if size <= 0:
        raise ValueError("CHUNK_SIZE must be > 0")
    if not (0 <= overlap < size):
        raise ValueError("0 <= CHUNK_OVERLAP < CHUNK_SIZE")

    chunks: List[str] = []
    step = size - overlap
    for start in range(0, len(text), step):
        end = start + size
        ch = text[start:end].strip()
        if ch:
            chunks.append(ch)
    return chunks


def ingest_pdf(path: str) -> None:
    """
    Full ingestion pipeline for a single PDF:

    - Read PDF text
    - Chunk it
    - Embed with Bedrock
    - Index into OpenSearch using HybridSearchEngine
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"No such file: {path}")

    print(f"[debug] Ingesting PDF: {path}")
    text = read_pdf_text(path)
    raw_chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

    basename = os.path.basename(path)

    # Prepare DocumentChunk objects with metadata (no embeddings yet)
    chunks: List[DocumentChunk] = []
    for i, ch in enumerate(raw_chunks):
        meta = ChunkMetadata(
            source=basename,
            chunk_id=md5(f"{basename}-{i}".encode("utf-8")).hexdigest(),
            page=None,   # could be set if you track pages
            url=None,
            extra={"chunk_index": i},
        )
        chunks.append(DocumentChunk(content=ch, metadata=meta))


    os_client = get_opensearch_client()
    create_index_if_needed(os_client)

    bedrock_client = get_bedrock_client(profile="ai-lab-sandbox")
    embedder = BedrockEmbeddingProvider(bedrock_client, BEDROCK_MODEL_ID)

    vector_store = OpenSearchVectorStore(os_client, INDEX_NAME)
    keyword_store = OpenSearchKeywordStore(os_client, INDEX_NAME)

    engine = HybridSearchEngine(
        vector_store=vector_store,
        keyword_store=keyword_store,
        embedder=embedder,
    )

    # Index (engine will call embedder if compute_embeddings=True)
    engine.index(chunks, compute_embeddings=True)
    print(f"Ingested {len(chunks)} chunks into '{INDEX_NAME}'")


if __name__ == "__main__":
    default_pdf = os.path.join(FILE_DIR, "Data_feminism_Chapter1.pdf")
    print(f"[debug] Default FILE_DIR={FILE_DIR}")
    print(f"[debug] Default target PDF={default_pdf}")

    ingest_pdf(default_pdf)
