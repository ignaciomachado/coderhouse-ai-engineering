"""
Cliente MCP para conectarse al servidor y ejecutar herramientas.

Soporta dos modos de transporte:
- stdio: el cliente lanza el servidor como subproceso (recomendado para desarrollo)
- SSE: conexión HTTP para servidores remotos (producción)
"""
import asyncio
import logging
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger(__name__)


class MCPClient:
    """
    Cliente MCP con soporte para llamadas síncronas y asíncronas.

    Ejemplo de uso:
        client = MCPClient()
        result = client.call_tool("calculate", {"expression": "2 + 2"})
        print(result)  # "4.0"
    """

    def __init__(self, server_script: str = "adaptadores_mcp/server.py"):
        self._server_script = server_script
        self._server_params = StdioServerParameters(
            command="python",
            args=["-m", "adaptadores_mcp.server"],
        )

    async def _call_tool_async(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Llama a una herramienta del servidor MCP de forma asíncrona."""
        async with stdio_client(self._server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)

                # Extraer texto del resultado
                if result.content:
                    return result.content[0].text if hasattr(result.content[0], "text") else str(result.content[0])
                return ""

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Versión síncrona del cliente. Útil para integración con código no-async."""
        return asyncio.run(self._call_tool_async(tool_name, arguments))

    async def list_tools_async(self) -> list[dict]:
        """Lista todas las herramientas disponibles en el servidor."""
        async with stdio_client(self._server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_response = await session.list_tools()
                return [
                    {
                        "nombre": tool.name,
                        "descripcion": tool.description,
                        "parametros": tool.inputSchema,
                    }
                    for tool in tools_response.tools
                ]

    def list_tools(self) -> list[dict]:
        """Lista herramientas disponibles (versión síncrona)."""
        return asyncio.run(self.list_tools_async())
