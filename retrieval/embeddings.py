from typing import List
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

from config import get_settings


class LocalEmbeddings(Embeddings):
    """Embeddings locales usando sentence-transformers. No requiere API key."""

    def __init__(self, model_name: str | None = None):
        settings = get_settings()
        self._model = SentenceTransformer(model_name or settings.embedding_model)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = self._model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        embedding = self._model.encode([text], show_progress_bar=False)
        return embedding[0].tolist()
