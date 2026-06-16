from typing import List
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from config import get_settings


class Reranker:
    """
    Re-ranker basado en cross-encoder.

    A diferencia de los bi-encoders (usados en la recuperación inicial),
    el cross-encoder procesa query + documento juntos, logrando mayor
    precisión a costa de mayor latencia. Se aplica solo al top-k inicial.
    """

    def __init__(self, model_name: str | None = None):
        settings = get_settings()
        self._model = CrossEncoder(model_name or settings.reranker_model)
        self._top_k = settings.top_k_rerank

    def rerank(self, query: str, documents: List[Document], top_k: int | None = None) -> List[Document]:
        """
        Re-rankea documentos por relevancia respecto a la query.
        Devuelve los top_k documentos ordenados de mayor a menor relevancia.
        """
        if not documents:
            return []

        top_k = top_k or self._top_k
        pairs = [[query, doc.page_content] for doc in documents]
        scores = self._model.predict(pairs)

        # Agregar score como metadata y ordenar
        scored_docs = sorted(
            zip(scores, documents),
            key=lambda x: x[0],
            reverse=True,
        )

        result = []
        for score, doc in scored_docs[:top_k]:
            doc_copy = Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "rerank_score": float(score)},
            )
            result.append(doc_copy)

        return result

    def rerank_with_scores(self, query: str, documents: List[Document]) -> List[tuple[float, Document]]:
        """Devuelve pares (score, documento) para mayor control."""
        if not documents:
            return []

        pairs = [[query, doc.page_content] for doc in documents]
        scores = self._model.predict(pairs)

        return sorted(
            zip(scores.tolist(), documents),
            key=lambda x: x[0],
            reverse=True,
        )
