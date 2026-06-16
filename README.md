# Sistema RAG en Producción — CoderHouse AI Engineering

Repositorio final del curso de AI Engineering. Implementa un sistema RAG completo y listo para producción con orquestación LangChain, agente cíclico LangGraph, integración MCP y observabilidad con LangSmith y Arize Phoenix.

## Arquitectura

```
┌─────────────────────────────────────────────────────────────────┐
│                         FastAPI (main.py)                        │
│                    POST /ask  |  GET /metrics                    │
└────────────────────────┬────────────────────────────────────────┘
                         │
          ┌──────────────▼──────────────┐
          │      Agente (LangGraph)      │
          │                             │
          │  ┌──────────────────────┐   │
          │  │  retrieve ◄──────────┼───┼── (ciclo si no es suficiente)
          │  │      │               │   │
          │  │   rerank             │   │
          │  │      │               │   │
          │  │   generate           │   │
          │  │      │               │   │
          │  │   evaluate ──────────┘   │
          │  └──────────────────────┘   │
          └──────────────────────────────┘
                    │          │          │
          ┌─────────┘    ┌─────┘    ┌────┘
          ▼              ▼          ▼
     [retrieval/]   [ranking/]  [orquestacion/]
     ChromaDB       CrossEncoder  LangChain
     sentence-trans               RAG Prompt
                    
          ┌──────────────────────────────┐
          │    adaptadores_mcp/          │
          │  MCP Server: search_web,     │
          │  calculate, summarize, ...   │
          └──────────────────────────────┘
          
          ┌──────────────────────────────┐
          │    observabilidad/           │
          │  LangSmith + Arize Phoenix   │
          │  Métricas, trazas, costos    │
          └──────────────────────────────┘
```

## Estructura del Repositorio

```
coderhouse-ai-engineering/
├── main.py                    # API FastAPI + lifecycle de componentes
├── config.py                  # Configuración centralizada (pydantic-settings)
├── requirements.txt           # Dependencias
├── .env.example               # Variables de entorno requeridas
│
├── retrieval/                 # Módulo RAG: indexación y búsqueda semántica
│   ├── embeddings.py          # sentence-transformers local (sin API key)
│   ├── vector_store.py        # ChromaDB wrapper
│   ├── document_loader.py     # Carga y chunking de documentos
│   └── retriever.py           # Interfaz principal de recuperación
│
├── ranking/                   # Módulo de re-ranking
│   └── reranker.py            # Cross-encoder: reordena por relevancia real
│
├── orquestacion/              # Módulo LangChain
│   ├── chain.py               # Pipeline RAG (LCEL)
│   └── prompts.py             # Templates de prompts
│
├── agente/                    # Agente cíclico LangGraph
│   ├── state.py               # Definición del estado del grafo
│   ├── nodes.py               # Nodos: retrieve, rerank, generate, evaluate
│   └── graph.py               # Construcción y compilación del grafo
│
├── adaptadores_mcp/           # Model Context Protocol
│   ├── server.py              # Servidor MCP con herramientas (FastMCP)
│   └── client.py              # Cliente MCP (stdio transport)
│
├── observabilidad/            # Monitoring e instrumentación
│   ├── setup.py               # Configuración LangSmith + Arize Phoenix
│   └── metrics.py             # Colector de métricas personalizado
│
├── despliegue/                # Infraestructura
│   ├── Dockerfile             # Imagen Docker multi-stage
│   ├── docker-compose.yaml    # Stack local con Phoenix incluido
│   └── kubernetes/
│       ├── deployment.yaml    # Deployments + HPA autoescalado
│       ├── service.yaml       # Services + Ingress
│       └── configmap.yaml     # Configuración no-sensible
│
├── data/
│   └── sample_docs/           # Base de conocimiento de ejemplo
│       └── ai_engineering.txt # Conceptos del curso
│
└── tests/
    ├── test_retrieval.py      # Tests del módulo de recuperación
    ├── test_agent.py          # Tests del agente LangGraph
    └── test_mcp.py            # Tests de herramientas MCP
```

## Instalación y Configuración

### 1. Clonar y configurar entorno

```bash
git clone <repo-url>
cd coderhouse-ai-engineering

# Crear y activar entorno virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Instalar dependencias
pip install -r requirements.txt
```

### 2. Configurar variables de entorno

```bash
cp .env.example .env
# Editar .env con tu ANTHROPIC_API_KEY (mínimo requerido)
```

Variables mínimas requeridas:
```bash
ANTHROPIC_API_KEY=tu_api_key_aqui
```

Variables opcionales para observabilidad:
```bash
LANGCHAIN_API_KEY=tu_langsmith_key      # Para trazas en LangSmith
LANGCHAIN_TRACING_V2=true
```

### 3. Ejecutar localmente

```bash
python main.py
# API disponible en http://localhost:8000
# Documentación en http://localhost:8000/docs
```

## Uso de la API

### Consulta con agente cíclico (recomendado)

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Qué es RAG y cómo funciona?", "use_agent": true}'
```

Respuesta:
```json
{
  "query_id": "a1b2c3d4",
  "question": "¿Qué es RAG y cómo funciona?",
  "answer": "RAG (Retrieval-Augmented Generation) es un patrón...",
  "docs_used": 3,
  "iterations": 1,
  "latency_ms": 2340.5
}
```

### Indexar nuevos documentos

```bash
curl -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["Tu documento aquí..."],
    "metadata": [{"source": "manual", "topic": "RAG"}]
  }'
```

### Ver métricas del sistema

```bash
curl http://localhost:8000/metrics
```

## Despliegue con Docker

```bash
cd despliegue
docker-compose up -d

# La API queda disponible en http://localhost:8000
# Arize Phoenix UI en http://localhost:6006
```

## Despliegue en Kubernetes

```bash
# Aplicar manifiestos en orden
kubectl apply -f despliegue/kubernetes/configmap.yaml
kubectl apply -f despliegue/kubernetes/deployment.yaml
kubectl apply -f despliegue/kubernetes/service.yaml

# Editar el secret con las API keys reales
kubectl edit secret rag-secrets -n ai-engineering

# Verificar pods
kubectl get pods -n ai-engineering

# Ver logs
kubectl logs -f deployment/rag-api -n ai-engineering
```

## Ejecutar Tests

```bash
# Todos los tests
pytest tests/ -v

# Solo un módulo
pytest tests/test_mcp.py -v
pytest tests/test_agent.py -v
pytest tests/test_retrieval.py -v
```

## Servidor MCP

El servidor MCP expone herramientas que el agente puede invocar de forma segura:

| Herramienta | Descripción |
|---|---|
| `search_web` | Búsqueda web (simulada, reemplazar con API real) |
| `calculate` | Calculadora matemática segura |
| `get_current_datetime` | Fecha y hora actual |
| `summarize_text` | Resumen extractivo de texto |

Ejecutar el servidor MCP standalone:
```bash
python -m adaptadores_mcp.server
```

## Flujo del Agente Cíclico

```
Pregunta del usuario
       │
   [retrieve] ──── Busca top-10 docs similares en ChromaDB
       │
   [rerank]  ──── Cross-encoder reordena y selecciona top-3
       │
   [generate] ─── LLM genera respuesta con el contexto
       │
   [evaluate] ─── LLM evalúa si la respuesta es suficiente
       │
   ¿Suficiente?
   ├── Sí ──► Retorna respuesta final
   └── No ──► Refina la query y vuelve a [retrieve]
              (máximo 3 iteraciones para evitar bucles infinitos)
```

## Decisiones Arquitectónicas

### ¿Por qué ChromaDB?
Fácil de usar en desarrollo, no requiere servicios externos, datos persistidos localmente. En producción se puede migrar a Pinecone o Weaviate sin cambiar la interfaz.

### ¿Por qué sentence-transformers local?
Cero costo de API para embeddings, privacidad de datos (no salen del servidor), baja latencia. El modelo `all-MiniLM-L6-v2` ofrece excelente balance calidad/velocidad.

### ¿Por qué LangGraph en lugar de solo LangChain?
LangGraph permite el ciclo de retroalimentación evaluate→retrieve, esencial para mejorar respuestas iterativamente. Con LangChain puro, el flujo sería siempre lineal.

### ¿Por qué MCP?
Separa la lógica del agente de las herramientas externas. El agente no ejecuta código arbitrario; solo puede llamar funciones explícitamente definidas en el servidor MCP. Esto mejora la seguridad y la auditabilidad.

### ¿Por qué dos sistemas de observabilidad?
LangSmith: mejor para debugging de cadenas LangChain, muy integrado. Arize Phoenix: mejor para análisis de calidad de respuestas y detección de drift. En producción se usaría uno o ambos según el presupuesto.

## Métricas de Calidad

| Métrica | Descripción | Umbral recomendado |
|---|---|---|
| Latencia total | Tiempo de respuesta end-to-end | < 5 segundos |
| Latencia recuperación | Solo el tiempo de ChromaDB | < 200ms |
| Tasa de respuestas suficientes | Respuestas que pasan evaluación en iteración 1 | > 80% |
| Tasa de alucinaciones estimada | 1 - tasa de respuestas suficientes | < 20% |
| Promedio iteraciones | Ciclos del agente por query | < 1.5 |

## Autor

Ignacio Machado — CoderHouse AI Engineering — 2026
