"""Find the complaints that best match a question.

1. Search by meaning (embeddings) and by exact words (BM25).
2. Merge both lists, so a complaint that ranks well in either one can win.
3. Re-rank the best candidates with a model that reads the question and passage together.
"""

import re
from collections.abc import Callable
from functools import cached_property
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from rank_bm25 import BM25Okapi

MODELS = Path(__file__).resolve().parents[1] / "models"  # downloaded on the first start
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
TOP_K = 4
MAX_DISTANCE = 0.65  # cosine distance; a question further than this from everything is refused
POOL = 30  # complaints taken from each search
RERANK = 15  # merged complaints that are re-ranked
RRF_K = 60  # usual constant for reciprocal rank fusion

Reranker = Callable[[str, list[str]], list[float]]


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def load_reranker() -> Reranker:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    model = TextCrossEncoder(RERANK_MODEL, cache_dir=str(MODELS))
    return lambda question, texts: list(model.rerank(question, texts))


def merge(*rankings: list[str]) -> list[str]:
    """Reciprocal rank fusion: only positions count, so the two scores need no scaling."""
    points: dict[str, float] = {}
    for ranking in rankings:
        for place, key in enumerate(ranking, 1):
            points[key] = points.get(key, 0) + 1 / (RRF_K + place)
    return sorted(points, key=lambda key: -points[key])


class Search:
    def __init__(
        self, store: VectorStore, passages: list[Document], reranker: Reranker | None = None
    ) -> None:
        self.store = store
        self.passages = passages
        if reranker:
            self.reranker = reranker

    @cached_property
    def reranker(self) -> Reranker:
        return load_reranker()

    @cached_property
    def bm25(self) -> BM25Okapi:
        return BM25Okapi([words(doc.page_content) for doc in self.passages])

    def by_meaning(self, question: str, product: str | None = None) -> list[Document]:
        """Closest passages, or nothing when even the closest one is too far away."""
        where = {"product": product} if product else None
        hits = self.store.similarity_search_with_score(question, k=POOL * 2, filter=where)
        return [doc for doc, _ in hits] if hits and hits[0][1] <= MAX_DISTANCE else []

    def by_words(self, question: str, product: str | None = None) -> list[Document]:
        """Passages that share words with the question."""
        scores = self.bm25.get_scores(words(question))
        best = (self.passages[i] for i in np.argsort(-scores, kind="stable") if scores[i])
        return [doc for doc in best if product in (None, doc.metadata["product"])][: POOL * 2]

    def __call__(
        self, question: str, product: str | None = None, *, hybrid: bool = True, rerank: bool = True
    ) -> list[Document]:
        """Up to TOP_K different complaints. The two switches are for evaluate.py."""
        meaning = self.by_meaning(question, product)
        if not meaning:
            return []
        results = [meaning, self.by_words(question, product)] if hybrid else [meaning]
        passages: dict[str, list[Document]] = {}  # the matching passages of each complaint
        for doc in (doc for result in results for doc in result):
            group = passages.setdefault(doc.metadata["complaint_id"], [])
            if doc.page_content not in [other.page_content for other in group]:
                group.append(doc)
        rankings = [
            list(dict.fromkeys(doc.metadata["complaint_id"] for doc in result))[:POOL]
            for result in results
        ]
        best = [passages[key] for key in merge(*rankings)]
        if rerank:
            pairs = [(doc, group) for group in best[:RERANK] for doc in group]
            scores = self.reranker(question, [doc.page_content for doc, _ in pairs])
            order = sorted(zip(scores, pairs, strict=True), key=lambda item: -item[0])
            best = list({id(group): group for _, (_, group) in order}.values())
        return [group[0] for group in best[:TOP_K]]
