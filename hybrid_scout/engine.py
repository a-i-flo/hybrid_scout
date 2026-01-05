from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import json

try:
    from opensearchpy import OpenSearch, helpers  
except ImportError:  
    OpenSearch = None
    helpers = None


@dataclass
class ChunkMetadata:
    source: str
    chunk_id: str
    page: Optional[int] = None
    url: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentChunk:
    content: str
    metadata: ChunkMetadata
    embedding: Optional[Sequence[float]] = None


@dataclass
class SearchResult:
    chunk: DocumentChunk
    score: float
    semantic_score: Optional[float] = None
    keyword_score: Optional[float] = None



class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, text: str) -> Sequence[float]:
        ...


class BedrockEmbeddingProvider(EmbeddingProvider):
    def __init__(self, bedrock_client, model_id: str):
        self.client = bedrock_client
        self.model_id = model_id

    def embed(self, text: str) -> Sequence[float]:
        body = {"inputText": text}
        response = self.client.invoke_model(
            modelId=self.model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
        )
        payload = json.loads(response["body"].read())
        return payload["embedding"]



class VectorStore(ABC):
    @abstractmethod
    def index(self, chunks: Iterable[DocumentChunk]) -> None:
        ...

    @abstractmethod
    def search(
        self,
        query_embedding: Sequence[float],
        k: int = 10,
    ) -> List[Tuple[DocumentChunk, float]]:
        ...


class KeywordStore(ABC):
    @abstractmethod
    def index(self, chunks: Iterable[DocumentChunk]) -> None:
        ...

    @abstractmethod
    def search(
        self,
        query: str,
        k: int = 10,
    ) -> List[Tuple[DocumentChunk, float]]:
        ...


class HybridSearchEngine:
    def __init__(
        self,
        vector_store: Optional[VectorStore],
        keyword_store: Optional[KeywordStore],
        embedder: Optional[EmbeddingProvider] = None,
    ):
        self.vector_store = vector_store
        self.keyword_store = keyword_store
        self.embedder = embedder

    # indexing 

    def index(
        self,
        chunks: Iterable[DocumentChunk],
        compute_embeddings: bool = True,
    ) -> None:
        chunks = list(chunks)

        if self.vector_store is not None:
            if compute_embeddings:
                if self.embedder is None:
                    raise RuntimeError("No embedder set but compute_embeddings=True")
                for c in chunks:
                    if c.embedding is None:
                        c.embedding = self.embedder.embed(c.content)
            self.vector_store.index(chunks)

        if self.keyword_store is not None:
            self.keyword_store.index(chunks)


    def search(
        self,
        query: str,
        k: int = 10,
        semantic_weight: float = 0.5,
        semantic_k: Optional[int] = None,
        keyword_k: Optional[int] = None,
    ) -> List[SearchResult]:
        if not (0.0 <= semantic_weight <= 1.0):
            raise ValueError("semantic_weight must be in [0, 1]")

        semantic_k = semantic_k or max(k, 10)
        keyword_k = keyword_k or max(k, 10)

        semantic_results: List[Tuple[DocumentChunk, float]] = []
        keyword_results: List[Tuple[DocumentChunk, float]] = []

        # semantic branch
        if self.vector_store is not None and self.embedder is not None:
            q_emb = self.embedder.embed(query)
            semantic_results = self.vector_store.search(q_emb, k=semantic_k)

        # keyword branch
        if self.keyword_store is not None:
            keyword_results = self.keyword_store.search(query, k=keyword_k)

        sem_scores = {id(c): s for c, s in semantic_results}
        kw_scores = {id(c): s for c, s in keyword_results}

        sem_norm = self._normalize_scores(sem_scores)
        kw_norm = self._normalize_scores(kw_scores)

        all_chunks: Dict[int, DocumentChunk] = {}
        for c, _ in semantic_results:
            all_chunks[id(c)] = c
        for c, _ in keyword_results:
            all_chunks[id(c)] = c

        fused: List[SearchResult] = []
        for key, chunk in all_chunks.items():
            s_sem = sem_norm.get(key)
            s_kw = kw_norm.get(key)

            s_sem_eff = s_sem if s_sem is not None else 0.0
            s_kw_eff = s_kw if s_kw is not None else 0.0

            final_score = semantic_weight * s_sem_eff + (1.0 - semantic_weight) * s_kw_eff

            fused.append(
                SearchResult(
                    chunk=chunk,
                    score=final_score,
                    semantic_score=s_sem,
                    keyword_score=s_kw,
                )
            )

        fused.sort(key=lambda r: r.score, reverse=True)
        return fused[:k]

    @staticmethod
    def _normalize_scores(scores: Dict[int, float]) -> Dict[int, float]:
        if not scores:
            return {}
        values = list(scores.values())
        min_s, max_s = min(values), max(values)
        if max_s == min_s:
            return {k: 0.0 for k in scores.keys()}
        return {k: (v - min_s) / (max_s - min_s) for k, v in scores.items()}


#  OpenSearch implementations 

class OpenSearchVectorStore(VectorStore):
    def __init__(
        self,
        client: "OpenSearch",
        index_name: str,
        vector_field: str = "vector",
        content_field: str = "content",
        source_field: str = "source",
        chunk_id_field: str = "chunk_id",
        page_field: str = "page",
        url_field: str = "url",
    ):
        if OpenSearch is None:
            raise RuntimeError("opensearch-py is not installed")

        self.client = client
        self.index_name = index_name
        self.vector_field = vector_field
        self.content_field = content_field
        self.source_field = source_field
        self.chunk_id_field = chunk_id_field
        self.page_field = page_field
        self.url_field = url_field

    def index(self, chunks: Iterable[DocumentChunk]) -> None:
        if helpers is None:
            raise RuntimeError("opensearch-py.helpers is not available")

        actions = []
        for c in chunks:
            if c.embedding is None:
                raise ValueError("OpenSearchVectorStore requires chunk.embedding to be set")

            doc_id = c.metadata.chunk_id
            src: Dict[str, Any] = {
                self.content_field: c.content,
                self.vector_field: list(c.embedding),
                self.source_field: c.metadata.source,
                self.chunk_id_field: c.metadata.chunk_id,
            }
            if c.metadata.page is not None:
                src[self.page_field] = c.metadata.page
            if c.metadata.url is not None:
                src[self.url_field] = c.metadata.url

            for k, v in c.metadata.extra.items():
                if k not in src:
                    src[k] = v

            actions.append(
                {
                    "_op_type": "index",
                    "_index": self.index_name,
                    "_id": doc_id,
                    "_source": src,
                }
            )

        if actions:
            helpers.bulk(self.client, actions)

    def search(
        self,
        query_embedding: Sequence[float],
        k: int = 10,
    ) -> List[Tuple[DocumentChunk, float]]:
        body = {
            "size": k,
            "query": {
                "knn": {
                    self.vector_field: {
                        "vector": list(query_embedding),
                        "k": k,
                    }
                }
            },
        }

        resp = self.client.search(index=self.index_name, body=body)
        results: List[Tuple[DocumentChunk, float]] = []

        for hit in resp["hits"]["hits"]:
            src = hit["_source"]
            score = float(hit["_score"])

            metadata = ChunkMetadata(
                source=src.get(self.source_field, ""),
                chunk_id=src.get(self.chunk_id_field, hit["_id"]),
                page=src.get(self.page_field),
                url=src.get(self.url_field),
                extra={
                    k: v
                    for k, v in src.items()
                    if k
                    not in {
                        self.content_field,
                        self.vector_field,
                        self.source_field,
                        self.chunk_id_field,
                        self.page_field,
                        self.url_field,
                    }
                },
            )

            chunk = DocumentChunk(
                content=src.get(self.content_field, ""),
                metadata=metadata,
                embedding=None,
            )
            results.append((chunk, score))

        return results


class OpenSearchKeywordStore(KeywordStore):
    def __init__(
        self,
        client: "OpenSearch",
        index_name: str,
        content_field: str = "content",
        source_field: str = "source",
        chunk_id_field: str = "chunk_id",
        page_field: str = "page",
        url_field: str = "url",
    ):
        if OpenSearch is None:
            raise RuntimeError("opensearch-py is not installed")

        self.client = client
        self.index_name = index_name
        self.content_field = content_field
        self.source_field = source_field
        self.chunk_id_field = chunk_id_field
        self.page_field = page_field
        self.url_field = url_field

    def index(self, chunks: Iterable[DocumentChunk]) -> None:
        return

    def search(
        self,
        query: str,
        k: int = 10,
    ) -> List[Tuple[DocumentChunk, float]]:
        body = {
            "size": k,
            "query": {
                "match": {
                    self.content_field: {
                        "query": query
                    }
                }
            },
        }

        resp = self.client.search(index=self.index_name, body=body)
        results: List[Tuple[DocumentChunk, float]] = []

        for hit in resp["hits"]["hits"]:
            src = hit["_source"]
            score = float(hit["_score"])

            metadata = ChunkMetadata(
                source=src.get(self.source_field, ""),
                chunk_id=src.get(self.chunk_id_field, hit["_id"]),
                page=src.get(self.page_field),
                url=src.get(self.url_field),
                extra={
                    k: v
                    for k, v in src.items()
                    if k
                    not in {
                        self.content_field,
                        self.source_field,
                        self.chunk_id_field,
                        self.page_field,
                        self.url_field,
                        "vector",
                    }
                },
            )

            chunk = DocumentChunk(
                content=src.get(self.content_field, ""),
                metadata=metadata,
                embedding=None,
            )
            results.append((chunk, score))

        return results
