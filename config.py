"""
config.py:   central settings, loaded from environment variables.
"""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass
class Config:
    # LLM provider: "deepseek" | "gemini" | "groq"
    llm_provider: str = os.getenv("LLM_PROVIDER", "deepseek")

    # API keys (only the active provider's key is required)
    deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    gemini_api_key: str   = os.getenv("GEMINI_API_KEY", "")
    groq_api_key: str     = os.getenv("GROQ_API_KEY", "")
    openai_api_key: str   = os.getenv("OPENAI_API_KEY", "")

    # Model to use — falls back to the provider's default if not set
    model: str = os.getenv("MODEL", "")

    # ChromaDB
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./.chroma_db")
    chroma_collection:  str = os.getenv("CHROMA_COLLECTION", "documents")

    # Embedding model (local, no API key needed)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # Chunking (characters, not tokens — ~100–150 tokens per 512 chars)
    chunk_size:    int = int(os.getenv("CHUNK_SIZE", "512"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "64"))

    # Max chunks returned per summarize_document() call when summarizing
    # multiple documents in one response (prevents context overflow)
    max_chunks_multi_doc: int = int(os.getenv("MAX_CHUNKS_MULTI_DOC", "8"))

    # Source documents directory (used by query_csv to locate files on disk)
    docs_dir: str = os.getenv("DOCS_DIR", "./docs")

    # Retrieval
    top_k: int = int(os.getenv("TOP_K", "5"))

    # Agent loop guard
    max_iterations: int = int(os.getenv("MAX_ITERATIONS", "12"))


cfg = Config()
