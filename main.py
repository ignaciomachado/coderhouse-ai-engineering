"""
Punto de entrada principal del sistema RAG de AI Engineering.

Expone una API REST con FastAPI que integra todos los componentes:
- Retrieval (ChromaDB + sentence-transformers)
- Re-ranking (cross-encoder)
- Orquestación (LangChain)
- Agente cíclico (LangGraph)
- Observabilidad (LangSmith + Arize Phoenix)
"""
import logging
import uuid
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from config import get_settings
from observabilidad import setup_observability
from observabilidad.metrics import MetricsCollector, QueryMetrics
from retrieval import Retriever
from ranking import Reranker
from orquestacion import RAGChain
from agente.graph import run_agent

logger = logging.getLogger(__name__)
settings = get_settings()

# Estado global de componentes (inicializado en startup)
_components: dict = {}
_metrics = MetricsCollector()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Inicializa y destruye componentes al arrancar/apagar el servidor."""
    logger.info("Iniciando sistema RAG...")

    # Configurar observabilidad
    obs_status = setup_observability()
    logger.info(f"Observabilidad: {obs_status}")

    # Inicializar componentes principales
    _components["retriever"] = Retriever()
    _components["reranker"] = Reranker()
    _components["chain"] = RAGChain()

    # Indexar documentos de ejemplo si el store está vacío
    retriever: Retriever = _components["retriever"]
    if retriever.document_count == 0:
        logger.info("Vector store vacío - indexando documentos de ejemplo...")
        count = retriever.index_directory("data/sample_docs")
        logger.info(f"Indexados {count} chunks de documentos")

    logger.info(f"Sistema listo. Documentos en store: {retriever.document_count}")
    yield

    logger.info("Apagando sistema RAG...")
    _components.clear()


app = FastAPI(
    title="Sistema RAG - AI Engineering",
    description="API para el sistema RAG con agente cíclico LangGraph y observabilidad",
    version="1.0.0",
    lifespan=lifespan,
)


# ─────────────────────────── Schemas ───────────────────────────

class QueryRequest(BaseModel):
    question: str
    use_agent: bool = True  # True: LangGraph agent, False: RAG directo


class QueryResponse(BaseModel):
    query_id: str
    question: str
    answer: str
    docs_used: int
    iterations: int
    latency_ms: float


class IndexRequest(BaseModel):
    texts: list[str]
    metadata: Optional[list[dict]] = None


class HealthResponse(BaseModel):
    status: str
    documents_indexed: int
    observability: dict


# ─────────────────────────── Endpoints ───────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    """Verifica el estado del sistema."""
    retriever: Retriever = _components.get("retriever")
    return HealthResponse(
        status="ok",
        documents_indexed=retriever.document_count if retriever else 0,
        observability={"langsmith": bool(settings.langchain_api_key)},
    )


@app.post("/ask", response_model=QueryResponse)
async def ask(request: QueryRequest):
    """
    Endpoint principal. Responde una pregunta usando el pipeline RAG.

    Si use_agent=True, usa el agente cíclico de LangGraph (puede iterar
    varias veces para mejorar la respuesta).
    Si use_agent=False, usa el pipeline RAG directo (más rápido).
    """
    if not _components:
        raise HTTPException(status_code=503, detail="Sistema no inicializado")

    query_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()

    retriever: Retriever = _components["retriever"]
    reranker: Reranker = _components["reranker"]
    chain: RAGChain = _components["chain"]

    _metrics.start_timer(f"{query_id}_total")

    if request.use_agent:
        # Agente cíclico LangGraph
        final_state = run_agent(
            question=request.question,
            retriever=retriever,
            reranker=reranker,
            chain=chain,
        )
        answer = final_state.get("current_answer", "No se pudo generar respuesta.")
        docs_used = len(final_state.get("reranked_docs", []))
        iterations = final_state.get("iteration", 1)
    else:
        # Pipeline RAG directo (sin ciclos)
        docs = retriever.retrieve(request.question)
        reranked = reranker.rerank(request.question, docs)
        answer = chain.invoke(request.question, reranked)
        docs_used = len(reranked)
        iterations = 1

    latency_ms = (time.perf_counter() - start) * 1000

    # Registrar métricas
    _metrics.record_query(QueryMetrics(
        query_id=query_id,
        question=request.question,
        latency_total_ms=latency_ms,
        docs_reranked=docs_used,
        iterations=iterations,
        was_sufficient=True,
        answer_length=len(answer),
    ))

    return QueryResponse(
        query_id=query_id,
        question=request.question,
        answer=answer,
        docs_used=docs_used,
        iterations=iterations,
        latency_ms=round(latency_ms, 2),
    )


@app.post("/index")
async def index_documents(request: IndexRequest):
    """Indexa nuevos documentos en el vector store."""
    if not _components:
        raise HTTPException(status_code=503, detail="Sistema no inicializado")

    retriever: Retriever = _components["retriever"]
    count = retriever.index_texts(request.texts, request.metadata)

    return {"indexed_chunks": count, "total_documents": retriever.document_count}


@app.get("/metrics")
async def get_metrics():
    """Métricas de rendimiento del sistema."""
    return _metrics.get_summary()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level="info",
    )
