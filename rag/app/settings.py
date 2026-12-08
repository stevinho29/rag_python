import os
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

# Disable the cross-encoder reranker (e.g. RERANK_ENABLED=false in tests): results keep the vector-search order
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() == "true"

CHUNK_SIZE = 256  # 512 1024 change to test better performance

@dataclass(frozen=True)
class ModelProfile:
    hf_embedding: str  # tokenizer (chunking) and Chroma SentenceTransformer
    ollama_embedding: str
    ollama_inference: str


MODEL_PROFILES = {
    "qwen": ModelProfile("Qwen/Qwen3-Embedding-0.6B", "qwen3-embedding:0.6b", "qwen3:0.6b"),
    "baai": ModelProfile("BAAI/bge-m3", "bge-m3:latest", "qwen3:0.6b"),  # bge-m3 cannot generate
    "gemma": ModelProfile("google/embeddinggemma-2", "embeddinggemma-2:latest", "gemma2:2b"),
}

# Select the models with the MODEL_PROFILE environment variable
PROFILE = MODEL_PROFILES[os.getenv("MODEL_PROFILE", "qwen")]

EMBEDDING_MODEL = PROFILE.hf_embedding
OLLAMA_EMBEDDING_MODEL = PROFILE.ollama_embedding
OLLAMA_INFERENCE_MODEL = PROFILE.ollama_inference


def normalize_embedding_model(model: str):
    return model.replace("/", "-")


BGE_MAX_TOKENS = 8192


CHROMA_HOST = os.getenv("CHROMA_HOST", "chroma.web.lan")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))

LLM_HOST = os.getenv("LLM_HOST", "ollama.web.lan")
LLM_PORT = int(os.getenv("LLM_PORT", "11434"))
LLM_API_URL = f"http://{LLM_HOST}:{LLM_PORT}/v1"


INFERENCE_MODEL = "Qwen"
