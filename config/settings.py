"""
Configuration settings for the RAG system.
Loads environment variables and provides centralized configuration.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DB_PATH = BASE_DIR / os.getenv("VECTOR_DB_PATH", "./vector_store")

# Database configuration
POSTGRES_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "port": int(os.getenv("POSTGRES_PORT", "5432")),
    "database": os.getenv("POSTGRES_DB", "rag_legal"),
    "user": os.getenv("POSTGRES_USER", "rag_user"),
    "password": os.getenv("POSTGRES_PASSWORD", ""),
}

# Vector database configuration
VECTOR_DB_CONFIG = {
    "type": os.getenv("VECTOR_DB_TYPE", "chroma"),
    "path": str(VECTOR_DB_PATH),
}

# LLM API configuration
LLM_CONFIG = {
    "groq_api_key": os.getenv("GROQ_API_KEY", ""),
    "openai_api_key": os.getenv("OPENAI_API_KEY", ""),
    "default_model": "mixtral-8x7b-32768",  # Groq model
    "fallback_model": "gpt-4",
}

# Application settings
APP_CONFIG = {
    "secret_key": os.getenv("APP_SECRET_KEY", "dev-secret-key-change-in-production"),
    "debug": os.getenv("DEBUG_MODE", "False").lower() == "true",
    "chunk_size": 1000,
    "chunk_overlap": 200,
    "max_tokens": 4096,
}

# Embedding configuration
EMBEDDING_CONFIG = {
    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
    "dimension": 384,
}