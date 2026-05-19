from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama").lower()
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "phi3")
    ollama_embedding_model: str = os.getenv("OLLAMA_EMBEDDING_MODEL", "phi3")
    chroma_dir: str = "chroma_db"
    collection_name: str = "youtube_knowledge_base"
    chunk_size: int = 900
    chunk_overlap: int = 150


settings = Settings()
