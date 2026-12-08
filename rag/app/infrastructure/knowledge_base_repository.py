
import logging

from chromadb import QueryResult
from chromadb.api.async_client import AsyncCollection

from app.entities import Source
from app.exceptions import NotFound

logger = logging.getLogger(__name__)

class KnowledgeBaseRepository:

    def __init__(self,collection: AsyncCollection):
        self.collection = collection

    async def get_by_id(self, entry_id: str) -> dict:

        get_result = await self.collection.get(ids=[entry_id], include=["embeddings", "metadatas", "documents", "uris"])
        if not get_result["ids"]:
            raise NotFound(f"Entry with ID {entry_id} not found")
        return Source(
            ids=get_result["ids"],
            embeddings=get_result["embeddings"],
            documents=get_result["documents"],
            uris=get_result["uris"],
            metadatas=get_result["metadatas"],
            included=get_result["included"]
        ) 
    
    async def get_by_text(self, text: str, top_k: int = 5) -> list[dict]:

        results = await self.collection.query(query_texts=[text], n_results=top_k)
        return results

    async def get_by_text_embedding(self, embedding: list[float], top_k: int = 5) -> list[dict]:
        results = await self.collection.query(query_embeddings=[embedding], n_results=top_k)
        return results
    
    async def query(self, document_contains: str | None = None, embeddings: list[list[float]] | None = None, texts: list[str] | None = [""], metadatas: dict[str, str] | None = None, top_k: int = 10) -> Source:

        query_results: QueryResult = await self.collection.query(
            query_texts=texts,
            query_embeddings=embeddings,
            n_results=top_k,
            where=metadatas,
            where_document={"$contains": document_contains} if document_contains else None,
            include=["embeddings", "metadatas", "documents", "distances", "uris"]
        )
        logger.info("Query results retrieved with success")

        source= Source(
            ids=query_results["ids"],
            embeddings=query_results["embeddings"],
            documents=query_results["documents"],
            uris=query_results["uris"],
            distances=query_results["distances"],
            metadatas=query_results["metadatas"],
            included=query_results["included"]
        ) 
        return source
    
    async def add_entry(self, entry: Source):
        # first delete any existing entries with the same source_hash to avoid duplicates
        for meta in entry.metadatas:
            if "source_id" in meta:
                source_id = meta["source_id"]
                await self.collection.delete(where={"source_id": source_id})
                break

        # then add the new entries
        await self.collection.add(
            ids=entry.ids,
            embeddings=entry.embeddings,  # computed by the embedder at ingestion, not recomputed by chroma
            metadatas=entry.metadatas,
            documents=entry.documents
        )

    async def delete_entry(self, entry_id: str):
        await self.collection.delete(ids=[entry_id])