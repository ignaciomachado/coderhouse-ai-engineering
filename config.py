from functools import lru_cache
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    anthropic_api_key: str = ""
    model_name: str = "claude-haiku-4-5-20251001"

    # Vector Store
    chroma_persist_directory: str = "./data/chroma_db"
    collection_name: str = "knowledge_base"

    # Embeddings & Re-ranking
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k_retrieval: int = 10
    top_k_rerank: int = 3

    # LangSmith
    langchain_tracing_v2: bool = False
    langchain_api_key: Optional[str] = None
    langchain_project: str = "coderhouse-ai-engineering"

    # Arize Phoenix
    phoenix_collector_endpoint: str = "http://localhost:6006"
    arize_api_key: Optional[str] = None
    arize_space_key: Optional[str] = None

    # MCP Server
    mcp_host: str = "localhost"
    mcp_port: int = 8001

    # API Server
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Agent
    max_agent_iterations: int = 3


@lru_cache
def get_settings() -> Settings:
    return Settings()
