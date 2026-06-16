"""Tests del agente cíclico LangGraph."""
import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage

from agente.state import AgentState
from agente.nodes import retrieve_node, rerank_node, generate_node, should_continue


class TestAgentNodes:
    """Tests de los nodos individuales del grafo."""

    def _make_state(self, **kwargs) -> AgentState:
        defaults = {
            "messages": [HumanMessage(content="¿Qué es RAG?")],
            "question": "¿Qué es RAG?",
            "refined_query": "¿Qué es RAG?",
            "retrieved_docs": [],
            "reranked_docs": [],
            "current_answer": "",
            "is_sufficient": False,
            "iteration": 0,
            "max_iterations": 3,
            "tool_context": None,
        }
        return {**defaults, **kwargs}

    def test_retrieve_node(self):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            Document(page_content="RAG combina recuperación con generación.")
        ]
        state = self._make_state()
        result = retrieve_node(state, retriever=mock_retriever)

        assert "retrieved_docs" in result
        assert len(result["retrieved_docs"]) == 1
        mock_retriever.retrieve.assert_called_once_with("¿Qué es RAG?", k=10)

    def test_retrieve_uses_refined_query(self):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = []
        state = self._make_state(refined_query="RAG Retrieval Augmented Generation")
        retrieve_node(state, retriever=mock_retriever)

        mock_retriever.retrieve.assert_called_once_with("RAG Retrieval Augmented Generation", k=10)

    def test_rerank_node(self):
        docs = [
            Document(page_content="RAG es un patrón de IA."),
            Document(page_content="LangChain facilita el desarrollo."),
        ]
        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = [docs[0]]
        state = self._make_state(retrieved_docs=docs)

        result = rerank_node(state, reranker=mock_reranker)

        assert "reranked_docs" in result
        mock_reranker.rerank.assert_called_once()

    def test_generate_node(self):
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "RAG es Retrieval-Augmented Generation."
        docs = [Document(page_content="RAG combina recuperación con generación.")]
        state = self._make_state(reranked_docs=docs)

        result = generate_node(state, chain=mock_chain)

        assert "current_answer" in result
        assert result["current_answer"] == "RAG es Retrieval-Augmented Generation."
        assert "messages" in result
        assert isinstance(result["messages"][0], AIMessage)

    def test_should_continue_when_sufficient(self):
        state = self._make_state(is_sufficient=True, iteration=1)
        assert should_continue(state) == "end"

    def test_should_continue_when_not_sufficient(self):
        state = self._make_state(is_sufficient=False, iteration=1, max_iterations=3)
        assert should_continue(state) == "retrieve"

    def test_should_continue_at_max_iterations(self):
        state = self._make_state(is_sufficient=False, iteration=3, max_iterations=3)
        assert should_continue(state) == "end"


class TestAgentGraph:
    """Tests de integración del grafo completo."""

    def test_graph_builds_without_error(self):
        from agente.graph import build_agent_graph

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            Document(page_content="RAG es Retrieval-Augmented Generation.")
        ]
        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = [
            Document(page_content="RAG es Retrieval-Augmented Generation.")
        ]
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "RAG combina recuperación y generación."
        mock_chain.llm = MagicMock()

        # Simular evaluación exitosa
        mock_eval_result = '{"es_suficiente": true, "razon": "respuesta completa"}'
        mock_chain.llm.__or__ = MagicMock(return_value=MagicMock(
            __or__=MagicMock(return_value=MagicMock(invoke=MagicMock(return_value=mock_eval_result)))
        ))

        graph = build_agent_graph(mock_retriever, mock_reranker, mock_chain)
        assert graph is not None
