"""Retrieval over the semantic layer.

The default retriever is TF-IDF (no API key, deterministic, fast). The interface is a single
`search(query, k)` method so it can be swapped for an embedding retriever backed by a vector
store (Chroma, FAISS, Azure AI Search) without touching the agent.
"""

from __future__ import annotations

from typing import Protocol

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .semantic import Document, documents


class Retriever(Protocol):
    def search(self, query: str, k: int = 4) -> list[Document]: ...


class TfidfRetriever:
    def __init__(self, docs: list[Document] | None = None) -> None:
        self.docs = docs if docs is not None else documents()
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, stop_words="english"
        )
        self._matrix = self._vectorizer.fit_transform([d.text for d in self.docs])

    def search(self, query: str, k: int = 4) -> list[Document]:
        scores = cosine_similarity(self._vectorizer.transform([query]), self._matrix)[0]
        ranked = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)
        return [self.docs[i] for i in ranked[:k] if scores[i] > 0]
