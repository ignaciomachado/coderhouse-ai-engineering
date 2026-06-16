from typing import Annotated, List, Optional
from typing_extensions import TypedDict
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    Estado del agente cíclico.

    LangGraph mantiene este estado a lo largo de todo el grafo.
    Cada nodo puede leer y actualizar campos del estado.
    """
    # Historial de mensajes (usa add_messages para append automático)
    messages: Annotated[List[BaseMessage], add_messages]

    # Pregunta original del usuario
    question: str

    # Query refinada para recuperación (puede cambiar en cada iteración)
    refined_query: str

    # Documentos recuperados del vector store
    retrieved_docs: List[Document]

    # Documentos después del re-ranking
    reranked_docs: List[Document]

    # Respuesta generada en el ciclo actual
    current_answer: str

    # Si la respuesta es suficientemente buena
    is_sufficient: bool

    # Iteración actual (para evitar ciclos infinitos)
    iteration: int

    # Máximo de iteraciones permitidas
    max_iterations: int

    # Contexto adicional de herramientas externas (MCP)
    tool_context: Optional[str]
