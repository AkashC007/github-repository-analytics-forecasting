from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


@dataclass(frozen=True)
class IssueDocument:
    issue_id: str
    repository: str
    title: str
    body: str = ""
    url: str = ""

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.body}".strip()


class Embedder(Protocol):
    dimension: int

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Credential-free vectorizer for local demos and deterministic tests."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self._vectorizer = HashingVectorizer(
            n_features=dimension,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
        )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self._vectorizer.transform(texts).toarray().astype(np.float32)


class SentenceTransformerEmbedder:
    """Semantic embeddings powered by an optional sentence-transformers model."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            message = "Install the 'search' project extra for semantic embeddings"
            raise RuntimeError(message) from exc
        self._model = SentenceTransformer(model_name)
        self.dimension = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self._model.encode(list(texts), normalize_embeddings=True))


class ElasticsearchIssueIndex:
    def __init__(self, client, embedder: Embedder, index_name: str = "github-issues") -> None:
        self.client = client
        self.embedder = embedder
        self.index_name = index_name

    def ensure_index(self) -> None:
        if self.client.indices.exists(index=self.index_name):
            return
        self.client.indices.create(
            index=self.index_name,
            mappings={
                "properties": {
                    "repository": {"type": "keyword"},
                    "title": {"type": "text"},
                    "body": {"type": "text"},
                    "url": {"type": "keyword", "index": False},
                    "embedding": {
                        "type": "dense_vector",
                        "dims": self.embedder.dimension,
                        "index": True,
                        "similarity": "cosine",
                    },
                }
            },
        )

    def index_documents(self, documents: Sequence[IssueDocument]) -> None:
        from elasticsearch.helpers import bulk

        self.ensure_index()
        embeddings = self.embedder.encode([document.text for document in documents])
        actions = []
        for document, embedding in zip(documents, embeddings, strict=True):
            source = asdict(document)
            source["embedding"] = embedding.tolist()
            actions.append(
                {
                    "_index": self.index_name,
                    "_id": document.issue_id,
                    "_source": source,
                }
            )
        bulk(self.client, actions)
        self.client.indices.refresh(index=self.index_name)

    def search(self, query: str, size: int = 10) -> list[dict]:
        vector = self.embedder.encode([query])[0].tolist()
        result = self.client.search(
            index=self.index_name,
            knn={"field": "embedding", "query_vector": vector, "k": size, "num_candidates": 100},
            size=size,
        )
        return [
            {"score": hit["_score"], **hit["_source"]}
            for hit in result["hits"]["hits"]
        ]
