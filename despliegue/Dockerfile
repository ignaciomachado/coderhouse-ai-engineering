FROM python:3.11-slim

# Variables de build
ARG APP_HOME=/app

# Metadatos
LABEL maintainer="AI Engineering Team"
LABEL description="Sistema RAG con LangGraph, LangChain y MCP"

WORKDIR ${APP_HOME}

# Instalar dependencias del sistema (necesarias para sentence-transformers)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copiar e instalar dependencias Python primero (aprovecha cache de Docker)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código fuente
COPY . .

# Crear directorio de datos persistentes
RUN mkdir -p data/chroma_db data/sample_docs

# Usuario no-root por seguridad
RUN useradd --create-home --shell /bin/bash appuser
RUN chown -R appuser:appuser ${APP_HOME}
USER appuser

# Exponer puerto de la API
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/health').raise_for_status()"

# Comando de inicio
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
