import logging
from time import time
from datetime import datetime

from app.infrastructure.llm import LLMEmbedder
from app.entities import Source
from app.chunk import get_chunks
from app.hash import hash_file

logger = logging.getLogger(__name__)


class IngestionCore:
    def __init__(self, embedder: LLMEmbedder):
        self.embedder = embedder

    async def ingest(self, text: str, filename: str, metadatas: dict):

        start = time()
        chunks = get_chunks(text)  # for embedding and storage in the knowledge base
        end = time()
        logger.info(f"took {end - start} secondes for chunking operation")

        meta = {
            "filename": filename,
            "date": datetime.now().date().isoformat(),
            "timestamp": datetime.now().timestamp(),
        } | metadatas

        start = time()

        # get embeddings
        start = time()
        embeddings = await self.embedder.get_embeddings(chunks)
        end = time()
        logger.info(f"took {end - start} secondes to get embeddings")

        start = time()
        source = Source(
            ids=[f"{metadatas["source_id"]}:{i}" for i, c in enumerate(chunks)],
            embeddings=embeddings,
            documents=[chunk for chunk in chunks],
            metadatas=[dict(meta) for _ in chunks],
        )
        end = time()
        logger.info(f"took {end - start} secondes for chunks hashing")
        return source
