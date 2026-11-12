import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

# Disable the cross-encoder reranker (e.g. RERANK_ENABLED=false in tests): results keep the vector-search order
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() == "true"

CHUNK_SIZE = 256  # 512 1024 change to test better performance

SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_BAAI = "BAAI/bge-m3"
SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_QWEN = "Qwen/Qwen3-Embedding-0.6B"
SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_GOOGLE = "google/embeddinggemma-2"

OLLAMA_EMBEDDING_MODEL_QWEN = "qwen3-embedding:0.6b"
OLLAMA_INFERENCE_MODEL_QWEN = "qwen3:0.6b"

def normalize_embedding_model(model: str):
    return model.replace("/", "-")


EMBEDDING_MODEL = SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_QWEN  # Change this to EMBEDDING_MODEL_QWEN or EMBEDDING_MODEL_GOOGLE as needed
BGE_MAX_TOKENS = 8192


CHROMA_HOST = "chroma.web.lan"
CHROMA_PORT = 8000

LLM_HOST = "ollama.web.lan"
LLM_PORT = 11434
LLM_API_URL = f"http://{LLM_HOST}:{LLM_PORT}/v1"


INFERENCE_MODEL = "Qwen"
