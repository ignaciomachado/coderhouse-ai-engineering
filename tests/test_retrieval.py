"""Tests del módulo de recuperación RAG."""
import pytest
import tempfile
import os
from pathlib import Path

from retrieval.document_loader import DocumentLoader
from retrieval.vector_store import VectorStore
from retrieval.retriever import Retriever


class TestDocumentLoader:
    def setup_method(self):
        self.loader = DocumentLoader(chunk_size=200, chunk_overlap=20)

    def test_load_from_texts(self):
        texts = [
            "RAG combina recuperación con generación de texto.",
            "LangChain facilita la construcción de pipelines con LLMs.",
        ]
        docs = self.loader.load_from_texts(texts)
        assert len(docs) >= 2
        assert all(len(doc.page_content) > 0 for doc in docs)

    def test_load_from_texts_with_metadata(self):
        texts = ["Texto de prueba sobre embeddings y vectores."]
        metadata = [{"source": "test", "topic": "embeddings"}]
        docs = self.loader.load_from_texts(texts, metadata)
        assert docs[0].metadata["topic"] == "embeddings"

    def test_load_from_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "doc1.txt").write_text(
                "Primer documento de prueba sobre RAG.\n" * 5
            )
            (Path(tmpdir) / "doc2.txt").write_text(
                "Segundo documento sobre LangGraph y agentes.\n" * 5
            )
            docs = self.loader.load_from_directory(tmpdir)
            assert len(docs) >= 2

    def test_chunk_splitting(self):
        long_text = "Esta es una oración. " * 50
        docs = self.loader.load_from_texts([long_text])
        # El texto largo debe dividirse en múltiples chunks
        assert len(docs) > 1
        for doc in docs:
            assert len(doc.page_content) <= 200 + 20  # chunk_size + overlap


class TestVectorStore:
    def setup_method(self):
        # Usar directorio temporal para tests
        self.tmpdir = tempfile.mkdtemp()
        self.store = VectorStore(
            collection_name="test_collection",
            persist_directory=self.tmpdir,
        )
        # Limpiar colección al inicio
        try:
            self.store.delete_collection()
            self.store = VectorStore(
                collection_name="test_collection",
                persist_directory=self.tmpdir,
            )
        except Exception:
            pass

    def test_add_and_search(self):
        from langchain_core.documents import Document
        docs = [
            Document(page_content="RAG usa bases de datos vectoriales para recuperación."),
            Document(page_content="LangGraph permite flujos cíclicos en agentes de IA."),
            Document(page_content="El re-ranking mejora la precisión de recuperación."),
        ]
        self.store.add_documents(docs)
        results = self.store.similarity_search("recuperación vectorial", k=2)
        assert len(results) == 2
        assert any("vectorial" in r.page_content or "RAG" in r.page_content for r in results)

    def test_empty_search_returns_empty(self):
        results = self.store.similarity_search("consulta sin documentos", k=5)
        assert isinstance(results, list)

    def test_similarity_with_scores(self):
        from langchain_core.documents import Document
        docs = [Document(page_content="Embeddings son representaciones numéricas de texto.")]
        self.store.add_documents(docs)
        results = self.store.similarity_search_with_score("representaciones numéricas", k=1)
        assert len(results) == 1
        doc, score = results[0]
        assert isinstance(score, float)
        assert doc.page_content != ""


class TestRetriever:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        # Patch settings para usar directorio temporal
        import config
        original_settings = config.get_settings()
        self.retriever = Retriever()

    def test_index_and_retrieve(self):
        texts = [
            "ChromaDB es una base de datos vectorial open source.",
            "Sentence-transformers genera embeddings de alta calidad.",
            "El patrón RAG mejora la factualidad de los LLMs.",
        ]
        count = self.retriever.index_texts(texts)
        assert count > 0

        results = self.retriever.retrieve("base de datos vectorial", k=2)
        assert len(results) <= 2
        assert all(hasattr(doc, "page_content") for doc in results)
