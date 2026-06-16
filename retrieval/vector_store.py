from typing import List, Optional
from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import get_settings
from retrieval.embeddings import LocalEmbeddings


class VectorStore:
    """
    Wrapper sobre ChromaDB para almacenar y recuperar documentos
    usando búsqueda semántica por similitud de coseno.
    """

    def __init__(self, collection_name: Optional[str] = None, persist_directory: Optional[str] = None):
        settings = get_settings()
        self._embeddings = LocalEmbeddings()
        self._collection_name = collection_name or settings.collection_name
        self._persist_directory = persist_directory or settings.chroma_persist_directory

        self._store = Chroma(
            collection_name=self._collection_name,
            embedding_function=self._embeddings,
            persist_directory=self._persist_directory,
        )

    def add_documents(self, documents: List[Document]) -> List[str]:
        """Indexa una lista de documentos en ChromaDB."""
        if not documents:
            return []
        return self._store.add_documents(documents)

    def similarity_search(self, query: str, k: int = 10) -> List[Document]:
        """Recupera los k documentos más similares a la consulta."""
        return self._store.similarity_search(query, k=k)

    def similarity_search_with_score(self, query: str, k: int = 10) -> List[tuple[Document, float]]:
        """Recupera documentos con sus scores de similitud."""
        return self._store.similarity_search_with_score(query, k=k)

    def delete_collection(self) -> None:
        """Elimina todos los documentos de la colección."""
        self._store.delete_collection()

    @property
    def count(self) -> int:
        """Número de documentos en la colección."""
        return self._store._collection.count()

    def as_retriever(self, k: int = 10):
        """Devuelve un retriever compatible con LangChain."""
        return self._store.as_retriever(search_kwargs={"k": k})
