from typing import List
from langchain_core.documents import Document

from config import get_settings
from retrieval.vector_store import VectorStore
from retrieval.document_loader import DocumentLoader


class Retriever:
    """
    Interfaz principal del módulo de recuperación.
    Orquesta la carga de documentos y la búsqueda semántica.
    """

    def __init__(self):
        settings = get_settings()
        self._settings = settings
        self._vector_store = VectorStore()
        self._loader = DocumentLoader()

    def index_directory(self, directory: str) -> int:
        """Carga e indexa todos los documentos de un directorio."""
        docs = self._loader.load_from_directory(directory)
        ids = self._vector_store.add_documents(docs)
        return len(ids)

    def index_texts(self, texts: List[str], metadata: List[dict] | None = None) -> int:
        """Indexa textos directamente."""
        docs = self._loader.load_from_texts(texts, metadata)
        ids = self._vector_store.add_documents(docs)
        return len(ids)

    def retrieve(self, query: str, k: int | None = None) -> List[Document]:
        """Recupera los documentos más relevantes para la consulta."""
        k = k or self._settings.top_k_retrieval
        return self._vector_store.similarity_search(query, k=k)

    def retrieve_with_scores(self, query: str, k: int | None = None) -> List[tuple[Document, float]]:
        """Recupera documentos con scores de relevancia."""
        k = k or self._settings.top_k_retrieval
        return self._vector_store.similarity_search_with_score(query, k=k)

    @property
    def document_count(self) -> int:
        return self._vector_store.count
