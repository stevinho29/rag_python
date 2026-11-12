from collections.abc import AsyncGenerator
import logging
import chromadb
from chromadb.api.async_client import AsyncCollection
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from app.settings import CHROMA_HOST, CHROMA_PORT, EMBEDDING_MODEL, normalize_embedding_model


logger = logging.getLogger(__name__)

# Use sentence-transformers for higher quality embeddings
embedding_fn = SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_MODEL,
)


async def create_chroma_collection(collection_name: str):
    client = await chromadb.AsyncHttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    collection = await client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


async def init_chroma_collection():
    """Initialize the Chroma collection with the specified embedding function."""
    collection_name = f"knowledge_base_{normalize_embedding_model(EMBEDDING_MODEL)}"
    collection = await create_chroma_collection(collection_name=collection_name)
    return collection


async def delete_chroma_collection(model_name:str):
    client = await chromadb.AsyncHttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    await client.delete_collection(name=model_name)

async def get_knowledge_base_collection() -> AsyncGenerator[AsyncCollection]:
    client = await chromadb.AsyncHttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    collection_name = f"knowledge_base_{normalize_embedding_model(EMBEDDING_MODEL)}"

    collection = await client.get_collection(
        collection_name, embedding_function=embedding_fn
    )
    yield collection


async def migrate_chroma_collection_data(
    old_collection_name: str, new_collection_name: str
):
    """Migrate data from old chroma collection to new one."""
    client = await chromadb.AsyncHttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    
    old_collection = await client.get_collection(name=old_collection_name, embedding_function=embedding_fn)
    # first insure the new collection is created
    new_collection = await create_chroma_collection(collection_name=new_collection_name)

    batch, offset = 500, 0

    while True:
        res = await old_collection.get(limit=batch, offset=offset, include=["documents", "metadatas"])
        if not res["ids"]:
            break
        await new_collection.add(ids=res["ids"], documents=res["documents"], metadatas=res["metadatas"])

        offset += batch
        logger.info(f"{offset} documents migrated with success")

    logger.info("migration executed with success")

    await client.delete_collection(name=old_collection_name)
    logger.info(f"old collection: {old_collection_name} deleted with success")
    
