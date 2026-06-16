from typing import List, Optional
from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from config import get_settings
from orquestacion.prompts import RAG_PROMPT, QUERY_REFINEMENT_PROMPT


def _format_context(documents: List[Document]) -> str:
    """Formatea documentos recuperados como contexto para el LLM."""
    if not documents:
        return "No se encontró contexto relevante."

    parts = []
    for i, doc in enumerate(documents, 1):
        source = doc.metadata.get("source", "Desconocido")
        score = doc.metadata.get("rerank_score", "N/A")
        parts.append(f"[{i}] Fuente: {source} (relevancia: {score})\n{doc.page_content}")

    return "\n\n---\n\n".join(parts)


class RAGChain:
    """
    Pipeline RAG usando LangChain.

    Orquesta:
    1. Formateo del contexto recuperado
    2. Construcción del prompt con historial
    3. Llamada al LLM
    4. Parseo de la respuesta
    """

    def __init__(self, model_name: Optional[str] = None):
        settings = get_settings()
        self._llm = ChatAnthropic(
            model=model_name or settings.model_name,
            anthropic_api_key=settings.anthropic_api_key,
            temperature=0.1,
            max_tokens=2048,
        )
        self._parser = StrOutputParser()
        self._chain = RAG_PROMPT | self._llm | self._parser
        self._refinement_chain = QUERY_REFINEMENT_PROMPT | self._llm | self._parser

    def invoke(
        self,
        question: str,
        documents: List[Document],
        chat_history: Optional[List[BaseMessage]] = None,
    ) -> str:
        """Genera una respuesta usando el contexto recuperado."""
        context = _format_context(documents)
        return self._chain.invoke({
            "question": question,
            "context": context,
            "chat_history": chat_history or [],
        })

    def refine_query(self, question: str, chat_history: Optional[List[BaseMessage]] = None) -> str:
        """Reformula la query para mejorar la recuperación."""
        history_text = "\n".join(
            f"{m.type}: {m.content}" for m in (chat_history or [])
        )
        return self._refinement_chain.invoke({
            "question": question,
            "chat_history": history_text or "Sin historial",
        })

    @property
    def llm(self) -> ChatAnthropic:
        return self._llm
