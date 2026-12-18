"""
Configuration settings for Construction-RAG system.
Loads environment variables using Pydantic Settings.
"""

from pathlib import Path
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application configuration settings."""
    
    # API Configuration
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_RELOAD: bool = True
    
    # Jina Embeddings Configuration
    JINA_API_KEY: str = ""
    JINA_API_URL: str = "https://api.jina.ai/v1"
    JINA_MODEL: str = "jina-embeddings-v3"
    JINA_DIMENSION: int = 1024
    JINA_BATCH_SIZE: int = 32
    JINA_USE_LOCAL: bool = False
    JINA_LOCAL_MODEL: str = "jinaai/jina-embeddings-v3"
    
    # Qdrant Vector Database Configuration
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_API_KEY: str = ""
    QDRANT_USE_CLOUD: bool = False
    QDRANT_CLOUD_URL: str = ""
    QDRANT_COLLECTION: str = "construction_docs"
    
    # LLM API Keys
    OPENAI_API_KEY: str = ""
    COHERE_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    GOOGLE_API_KEY: str = ""
    GROQ_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    
    # Document Storage Paths
    STORAGE_ORIGINAL: str = "./storage/original"
    STORAGE_PROCESSED: str = "./storage/processed"
    STORAGE_IMAGES: str = "./storage/images"
    STORAGE_TABLES: str = "./storage/tables"
    
    # Chunking Configuration
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    
    # Retrieval Configuration
    TOP_K_RETRIEVAL: int = 10
    TOP_K_RERANK: int = 5
    
    # LLM Configuration
    # Provider: gemini | groq | openrouter | openai | ollama
    LLM_PROVIDER: str = "gemini"
    LLM_TEMPERATURE: float = 0.1
    LLM_MAX_TOKENS: int = 2048
    LLM_TIMEOUT: float = 60.0
    LLM_MAX_RETRIES: int = 3
    LLM_MODEL: str = ""  # Generic fallback for OpenAI-compatible providers

    # Gemini Configuration (free tier: https://aistudio.google.com/apikey)
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta"

    # Groq Configuration (free plan: https://console.groq.com/keys)
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_MODEL: str = "openai/gpt-oss-120b"

    # OpenRouter Configuration (free models end with ":free")
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENROUTER_MODEL: str = ""
    OPENROUTER_SITE_URL: str = "http://localhost"

    # OpenAI / generic OpenAI-compatible configuration
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_MODEL: str = ""

    # Ollama local configuration (no API key required)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen3:8b"
    
    # RAG Configuration
    RAG_TOP_K: int = 5
    RAG_SCORE_THRESHOLD: float = 0.3
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    model_config = SettingsConfigDict(
        # Always load backend/.env, even when the process is started from
        # the repository root or another working directory.
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True
    )
    
    @property
    def qdrant_url(self) -> str:
        """Get Qdrant URL based on configuration."""
        if self.QDRANT_USE_CLOUD and self.QDRANT_CLOUD_URL:
            return self.QDRANT_CLOUD_URL
        return f"http://{self.QDRANT_HOST}:{self.QDRANT_PORT}"
    
    @staticmethod
    def _resolve_storage_path(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else BACKEND_ROOT / path

    @property
    def storage_paths(self) -> dict[str, Path]:
        """Get storage paths as absolute Path objects."""
        return {
            "original": self._resolve_storage_path(self.STORAGE_ORIGINAL),
            "processed": self._resolve_storage_path(self.STORAGE_PROCESSED),
            "images": self._resolve_storage_path(self.STORAGE_IMAGES),
            "tables": self._resolve_storage_path(self.STORAGE_TABLES),
        }


# Global settings instance
settings = Settings()
