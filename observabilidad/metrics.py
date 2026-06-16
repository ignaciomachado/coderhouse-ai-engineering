"""
Colector de métricas personalizado para el sistema RAG.

Métricas clave monitoreadas:
- Latencia de recuperación y generación
- Número de documentos recuperados y re-rankeados
- Calidad estimada de respuestas
- Iteraciones del agente cíclico
- Tasa de respuestas insuficientes (proxy de alucinaciones)
"""
import time
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import mean, median
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class QueryMetrics:
    query_id: str
    question: str
    latency_retrieve_ms: float = 0.0
    latency_rerank_ms: float = 0.0
    latency_generate_ms: float = 0.0
    latency_total_ms: float = 0.0
    docs_retrieved: int = 0
    docs_reranked: int = 0
    iterations: int = 0
    was_sufficient: bool = True
    answer_length: int = 0


class MetricsCollector:
    """
    Colector en memoria de métricas del sistema.

    En producción, exportaría a Prometheus/Grafana o directamente a Arize/LangSmith.
    """

    def __init__(self):
        self._queries: list[QueryMetrics] = []
        self._active_timers: dict[str, float] = {}

    def start_timer(self, metric_name: str) -> None:
        self._active_timers[metric_name] = time.perf_counter()

    def stop_timer(self, metric_name: str) -> float:
        """Retorna el tiempo transcurrido en milisegundos."""
        if metric_name not in self._active_timers:
            return 0.0
        elapsed = (time.perf_counter() - self._active_timers.pop(metric_name)) * 1000
        return elapsed

    def record_query(self, metrics: QueryMetrics) -> None:
        self._queries.append(metrics)
        logger.info(
            f"[metrics] query_id={metrics.query_id} "
            f"total={metrics.latency_total_ms:.0f}ms "
            f"docs={metrics.docs_reranked} "
            f"iter={metrics.iterations} "
            f"sufficient={metrics.was_sufficient}"
        )

    def get_summary(self) -> dict[str, Any]:
        """Resumen estadístico de todas las queries registradas."""
        if not self._queries:
            return {"total_queries": 0}

        latencies_total = [q.latency_total_ms for q in self._queries]
        latencies_retrieve = [q.latency_retrieve_ms for q in self._queries]
        latencies_generate = [q.latency_generate_ms for q in self._queries]
        sufficient_rate = sum(1 for q in self._queries if q.was_sufficient) / len(self._queries)

        return {
            "total_queries": len(self._queries),
            "latencia_total_ms": {
                "media": mean(latencies_total),
                "mediana": median(latencies_total),
                "max": max(latencies_total),
                "min": min(latencies_total),
            },
            "latencia_recuperacion_ms": {
                "media": mean(latencies_retrieve),
            },
            "latencia_generacion_ms": {
                "media": mean(latencies_generate),
            },
            "tasa_respuestas_suficientes": sufficient_rate,
            "tasa_alucinaciones_estimada": 1 - sufficient_rate,
            "promedio_iteraciones": mean(q.iterations for q in self._queries),
            "promedio_docs_rerankeados": mean(q.docs_reranked for q in self._queries),
        }

    def reset(self) -> None:
        self._queries.clear()
        self._active_timers.clear()
