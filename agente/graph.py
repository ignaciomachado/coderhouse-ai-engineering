"""
Grafo del agente cíclico construido con LangGraph.

Flujo:
    START
      |
   [retrieve]  <──────────────┐
      |                       │
   [rerank]                   │ (si la respuesta no es buena)
      |                       │
   [generate]                 │
      |                       │
   [evaluate] ────────────────┘
      |
     END  (si la respuesta es suficiente o se alcanzó max_iterations)
"""
from functools import partial
from langgraph.graph import StateGraph, END

from agente.state import AgentState
from agente.nodes import retrieve_node, rerank_node, generate_node, evaluate_node, should_continue
from config import get_settings


def build_agent_graph(retriever, reranker, chain):
    """
    Construye y compila el grafo del agente.

    Args:
        retriever: instancia de Retriever
        reranker: instancia de Reranker
        chain: instancia de RAGChain

    Returns:
        Grafo compilado de LangGraph
    """
    settings = get_settings()

    graph = StateGraph(AgentState)

    # Registrar nodos con dependencias inyectadas via partial
    graph.add_node("retrieve", partial(retrieve_node, retriever=retriever))
    graph.add_node("rerank", partial(rerank_node, reranker=reranker))
    graph.add_node("generate", partial(generate_node, chain=chain))
    graph.add_node("evaluate", partial(evaluate_node, llm=chain.llm))

    # Definir el flujo secuencial principal
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "generate")
    graph.add_edge("generate", "evaluate")

    # Borde condicional: decide si ciclar o terminar
    graph.add_conditional_edges(
        "evaluate",
        should_continue,
        {
            "retrieve": "retrieve",  # volver a buscar con query refinada
            "end": END,              # respuesta suficiente
        },
    )

    return graph.compile()


def run_agent(question: str, retriever, reranker, chain) -> dict:
    """
    Ejecuta el agente para una pregunta dada.

    Args:
        question: pregunta del usuario
        retriever, reranker, chain: componentes del pipeline

    Returns:
        Estado final con la respuesta y metadatos
    """
    from langchain_core.messages import HumanMessage
    settings = get_settings()

    compiled_graph = build_agent_graph(retriever, reranker, chain)

    initial_state = {
        "messages": [HumanMessage(content=question)],
        "question": question,
        "refined_query": question,
        "retrieved_docs": [],
        "reranked_docs": [],
        "current_answer": "",
        "is_sufficient": False,
        "iteration": 0,
        "max_iterations": settings.max_agent_iterations,
        "tool_context": None,
    }

    final_state = compiled_graph.invoke(initial_state)
    return final_state
