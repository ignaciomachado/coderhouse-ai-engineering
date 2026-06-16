import os
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentLoader:
    """Carga y divide documentos en chunks para indexar en el vector store."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def load_from_directory(self, directory: str) -> List[Document]:
        """Carga todos los archivos .txt de un directorio."""
        path = Path(directory)
        if not path.exists():
            raise FileNotFoundError(f"Directorio no encontrado: {directory}")

        loader = DirectoryLoader(
            str(path),
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        docs = loader.load()
        return self._splitter.split_documents(docs)

    def load_from_texts(self, texts: List[str], metadata: List[dict] | None = None) -> List[Document]:
        """Carga documentos desde strings."""
        metadata = metadata or [{} for _ in texts]
        docs = [Document(page_content=text, metadata=meta) for text, meta in zip(texts, metadata)]
        return self._splitter.split_documents(docs)

    def load_from_file(self, file_path: str) -> List[Document]:
        """Carga un archivo individual."""
        loader = TextLoader(file_path, encoding="utf-8")
        docs = loader.load()
        return self._splitter.split_documents(docs)
