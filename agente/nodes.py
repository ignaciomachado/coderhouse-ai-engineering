import json
import logging
from langchain_core.messages import AIMessage

from agente.state import AgentState
from config import get_settings

logger = logging.getLogger(__name__)


def retrieve_node(state: AgentState, retriever) -> dict:
    """
    Nodo de recuperación: busca documentos relevantes en el vector store.
    Usa la query refinada si está disponible, sino la pregunta original.
    """
    query = state.get("refined_query") or state["question"]
    settings = get_settings()

    logger.info(f"[retrieve] query='{query}' iteracion={state.get('iteration', 0)}")

    docs = retriever.retrieve(query, k=settings.top_k_retrieval)
    return {"retrieved_docs": docs}


def rerank_node(state: AgentState, reranker) -> dict:
    """
    Nodo de re-ranking: ordena los documentos recuperados por relevancia real.
    El cross-encoder evalúa cada par (query, documento) en conjunto.
    """
    query = state.get("refined_query") or state["question"]
    docs = state.get("retrieved_docs", [])

    logger.info(f"[rerank] {len(docs)} docs -> re-ranking")

    reranked = reranker.rerank(query, docs)
    return {"reranked_docs": reranked}


def generate_node(state: AgentState, chain) -> dict:
    """
    Nodo de generación: llama al LLM con el contexto re-rankeado.
    """
    question = state["question"]
    docs = state.get("reranked_docs", [])
    messages = state.get("messages", [])

    # Filtrar solo mensajes de historial previo (no el mensaje actual)
    chat_history = [m for m in messages if not isinstance(m, AIMessage)]

    logger.info(f"[generate] {len(docs)} docs en contexto")

    answer = chain.invoke(question, docs, chat_history=chat_history)
    return {
        "current_answer": answer,
        "messages": [AIMessage(content=answer)],
    }


def evaluate_node(state: AgentState, llm) -> dict:
    """
    Nodo de evaluación: determina si la respuesta es suficientemente buena.
    Si no, genera una query refinada para una nueva iteración.

    Este nodo es el corazón del ciclo: permite al agente autocorregirse.
    """
    from langchain_core.messages import HumanMessage
    from orquestacion.prompts import EVALUATION_PROMPT
    from langchain_core.output_parsers import StrOutputParser

    question = state["question"]
    answer = state.get("current_answer", "")
    docs = state.get("reranked_docs", [])
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 3)

    # Si ya alcanzamos el límite, forzar finalización
    if iteration >= max_iterations - 1:
        logger.info(f"[evaluate] Límite de iteraciones ({max_iterations}) alcanzado")
        return {"is_sufficient": True, "iteration": iteration + 1}

    context_text = "\n".join(doc.page_content[:200] for doc in docs[:3])

    try:
        eval_chain = EVALUATION_PROMPT | llm | StrOutputParser()
        result_text = eval_chain.invoke({
            "question": question,
            "answer": answer,
            "context": context_text,
        })

        # Limpiar posibles bloques markdown
        result_text = result_text.strip().removeprefix("```json").removesuffix("```").strip()
        result = json.loads(result_text)

        is_sufficient = result.get("es_suficiente", True)
        refined_query = result.get("query_refinada", question) if not is_sufficient else question

        logger.info(f"[evaluate] suficiente={is_sufficient} iteracion={iteration + 1}")

        return {
            "is_sufficient": is_sufficient,
            "refined_query": refined_query,
            "iteration": iteration + 1,
        }

    except (json.JSONDecodeError, Exception) as e:
        logger.warning(f"[evaluate] Error parseando evaluación: {e}. Asumiendo suficiente.")
        return {"is_sufficient": True, "iteration": iteration + 1}


def should_continue(state: AgentState) -> str:
    """
    Función condicional del grafo: decide si continuar ciclando o terminar.
    Retorna 'retrieve' para otra iteración o 'end' para finalizar.
    """
    if state.get("is_sufficient", True):
        return "end"
    if state.get("iteration", 0) >= state.get("max_iterations", 3):
        return "end"
    return "retrieve"
