"""
Servidor MCP (Model Context Protocol).

Expone herramientas que el agente puede invocar de forma segura y estandarizada.
El MCP garantiza que el LLM nunca ejecute código arbitrario directamente:
toda interacción pasa por el contrato definido en este servidor.

Ejecutar: python -m adaptadores_mcp.server
"""
import math
import json
import logging
from datetime import datetime
from typing import Any

from mcp.server.fastmcp import FastMCP

logger = logging.getLogger(__name__)

# Instancia del servidor MCP
mcp_server = FastMCP(
    name="AI Engineering Tools",
    instructions="Herramientas para el sistema RAG de AI Engineering.",
)


@mcp_server.tool()
def search_web(query: str, max_results: int = 5) -> str:
    """
    Busca información en la web.

    En producción, integraría APIs como Brave Search, Serper o Tavily.
    Esta implementación retorna resultados simulados para demostración.

    Args:
        query: término de búsqueda
        max_results: número máximo de resultados

    Returns:
        JSON con resultados de búsqueda
    """
    logger.info(f"[MCP:search_web] query='{query}' max_results={max_results}")

    # Resultados simulados - en producción usar una API real
    results = [
        {
            "titulo": f"Resultado {i+1} para '{query}'",
            "url": f"https://ejemplo.com/resultado-{i+1}",
            "snippet": f"Contenido relevante sobre {query} - fragmento {i+1}...",
        }
        for i in range(min(max_results, 5))
    ]

    return json.dumps({"query": query, "resultados": results}, ensure_ascii=False)


@mcp_server.tool()
def calculate(expression: str) -> str:
    """
    Evalúa expresiones matemáticas de forma segura.

    Soporta: operaciones básicas, potencias, raíces, trigonometría.
    NO ejecuta código arbitrario Python.

    Args:
        expression: expresión matemática (ej: "2 + 2", "sqrt(16)", "pi * r^2")

    Returns:
        Resultado numérico como string
    """
    logger.info(f"[MCP:calculate] expression='{expression}'")

    # Contexto seguro: solo funciones matemáticas
    safe_context = {
        "abs": abs, "round": round, "min": min, "max": max,
        "sqrt": math.sqrt, "pow": math.pow, "log": math.log,
        "log10": math.log10, "sin": math.sin, "cos": math.cos,
        "tan": math.tan, "pi": math.pi, "e": math.e,
    }

    try:
        # Bloquear acceso a builtins peligrosos
        result = eval(expression, {"__builtins__": {}}, safe_context)  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error al evaluar '{expression}': {str(e)}"


@mcp_server.tool()
def get_current_datetime(timezone: str = "UTC") -> str:
    """
    Retorna la fecha y hora actual.

    Args:
        timezone: zona horaria (ej: "UTC", "America/Argentina/Buenos_Aires")

    Returns:
        Fecha y hora formateada
    """
    logger.info(f"[MCP:get_current_datetime] timezone='{timezone}'")

    now = datetime.utcnow()
    return json.dumps({
        "datetime": now.isoformat(),
        "timezone": timezone,
        "formatted": now.strftime("%d/%m/%Y %H:%M:%S UTC"),
    })


@mcp_server.tool()
def summarize_text(text: str, max_sentences: int = 3) -> str:
    """
    Resume un texto extrayendo las oraciones más importantes.

    Implementación extractiva simple - en producción usar un modelo de summarization.

    Args:
        text: texto a resumir
        max_sentences: número de oraciones en el resumen

    Returns:
        Resumen del texto
    """
    logger.info(f"[MCP:summarize_text] {len(text)} chars -> {max_sentences} oraciones")

    sentences = [s.strip() for s in text.split(".") if len(s.strip()) > 20]
    selected = sentences[:max_sentences]
    return ". ".join(selected) + ("." if selected else "")


def create_mcp_server() -> FastMCP:
    """Retorna la instancia configurada del servidor MCP."""
    return mcp_server


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    mcp_server.run()
