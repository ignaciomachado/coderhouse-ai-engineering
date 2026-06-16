"""Tests de los adaptadores MCP."""
import pytest
import json
import math


class TestMCPTools:
    """Tests unitarios de las herramientas MCP (sin levantar el servidor)."""

    def test_calculate_basic_operations(self):
        from adaptadores_mcp.server import calculate
        assert calculate("2 + 2") == "4"
        assert calculate("10 - 3") == "7"
        assert calculate("4 * 5") == "20"
        assert calculate("10 / 4") == "2.5"

    def test_calculate_math_functions(self):
        from adaptadores_mcp.server import calculate
        assert calculate("sqrt(16)") == "4.0"
        assert float(calculate("pi")) == pytest.approx(math.pi, rel=1e-5)

    def test_calculate_invalid_expression(self):
        from adaptadores_mcp.server import calculate
        result = calculate("import os")
        assert "Error" in result

    def test_calculate_power(self):
        from adaptadores_mcp.server import calculate
        assert calculate("pow(2, 10)") == "1024.0"

    def test_search_web_returns_json(self):
        from adaptadores_mcp.server import search_web
        result = search_web("RAG LangChain")
        data = json.loads(result)
        assert "query" in data
        assert "resultados" in data
        assert len(data["resultados"]) > 0

    def test_search_web_respects_max_results(self):
        from adaptadores_mcp.server import search_web
        result = search_web("test query", max_results=2)
        data = json.loads(result)
        assert len(data["resultados"]) <= 2

    def test_get_current_datetime_returns_valid_json(self):
        from adaptadores_mcp.server import get_current_datetime
        result = get_current_datetime()
        data = json.loads(result)
        assert "datetime" in data
        assert "formatted" in data

    def test_summarize_text(self):
        from adaptadores_mcp.server import summarize_text
        text = "Primera oración sobre RAG. Segunda oración sobre embeddings. Tercera sobre LangChain. Cuarta sobre MCP."
        result = summarize_text(text, max_sentences=2)
        assert len(result) > 0
        # Debe tener máximo 2 oraciones
        sentences = [s for s in result.split(".") if s.strip()]
        assert len(sentences) <= 2

    def test_mcp_server_instance(self):
        from adaptadores_mcp.server import create_mcp_server, mcp_server
        server = create_mcp_server()
        assert server is mcp_server
        assert server.name == "AI Engineering Tools"
