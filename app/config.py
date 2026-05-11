from pydantic_settings import BaseSettings
from typing import Literal


class Settings(BaseSettings):
    # HuggingFace
    hf_api_token: str = ""
    hf_llm_model: str = "mistralai/Mistral-7B-Instruct-v0.3"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"

    # LLM provider
    llm_provider: Literal["huggingface", "ollama"] = "huggingface"

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "minirag"

    # Models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Retrieval
    top_k_retrieval: int = 10
    top_k_rerank: int = 3

    # Chunking
    default_chunk_strategy: Literal["fixed_size", "recursive", "semantic"] = "recursive"
    chunk_size: int = 512
    chunk_overlap: int = 64

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
