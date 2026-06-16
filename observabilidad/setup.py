"""
Configuración de observabilidad con LangSmith y Arize Phoenix.

LangSmith: trazas detalladas de cada llamada al LLM y cadenas LangChain.
Arize Phoenix: métricas de calidad de LLMs con interfaz visual local.
"""
import logging
import os
from typing import Optional

from config import get_settings

logger = logging.getLogger(__name__)


def setup_langsmith() -> bool:
    """
    Configura LangSmith para tracing automático de todas las cadenas LangChain.
    Solo activo si LANGCHAIN_API_KEY está configurado.
    """
    settings = get_settings()

    if not settings.langchain_api_key:
        logger.info("LangSmith deshabilitado (LANGCHAIN_API_KEY no configurado)")
        return False

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project

    logger.info(f"LangSmith habilitado - proyecto: {settings.langchain_project}")
    return True


def setup_arize_phoenix() -> bool:
    """
    Configura Arize Phoenix para observabilidad con OpenTelemetry.

    Phoenix puede correr localmente (phoenix.launch_app()) o conectarse
    a Arize Cloud con las credenciales configuradas.
    """
    settings = get_settings()

    try:
        import phoenix as px
        from openinference.instrumentation.langchain import LangChainInstrumentor
        from opentelemetry import trace as otel_trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        # Lanzar Phoenix localmente si no hay endpoint remoto configurado
        if not settings.arize_api_key:
            session = px.launch_app()
            endpoint = f"http://localhost:{session.port}/v1/traces"
            logger.info(f"Arize Phoenix local iniciado en: {session.url}")
        else:
            endpoint = settings.phoenix_collector_endpoint
            logger.info(f"Arize Phoenix conectado a: {endpoint}")

        # Configurar el tracer provider con OTLP exporter
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint))
        )
        otel_trace.set_tracer_provider(tracer_provider)

        # Instrumentar LangChain automáticamente
        LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

        logger.info("Arize Phoenix instrumentación habilitada")
        return True

    except ImportError:
        logger.warning("arize-phoenix no instalado. Ejecutar: pip install arize-phoenix")
        return False
    except Exception as e:
        logger.warning(f"Error configurando Arize Phoenix: {e}")
        return False


def setup_observability() -> dict[str, bool]:
    """
    Inicializa todos los sistemas de observabilidad.

    Returns:
        Dict con el estado de cada sistema {'langsmith': bool, 'arize': bool}
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    return {
        "langsmith": setup_langsmith(),
        "arize": setup_arize_phoenix(),
    }
