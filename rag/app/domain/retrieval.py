from app.infrastructure.knowledge_base_repository import KnowledgeBaseRepository
from app.cross_encoder import filter_results_by_distance, rerank
from app.entities import RetrievedDocument
from app.infrastructure.llm import LLMEmbedder

class Retrieval:

    def __init__(self, knowledge_repo:KnowledgeBaseRepository, embedder: LLMEmbedder):
        self.knowledge_repo = knowledge_repo
        self.embedder = embedder

    async def get_retrieval_context(self, query: str, top_k: int, distance_max: float = 0.5) -> list[RetrievedDocument]:
        embedding = await self.embedder.get_embedding(text=query)
       
        sources = await self.knowledge_repo.query(embeddings=[embedding], top_k=top_k)
        documents, ids, distances = sources.documents[0], sources.ids[0], sources.distances[0]
        metadatas = sources.metadatas[0] if sources.metadatas else [{} for _ in documents]

        ids, documents, metadatas, distances = filter_results_by_distance(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            distances=distances,
            distance_max=distance_max
        )
        # print("RETRIEVED DOCUMENTS:", sources)
        order = rerank(query=query, documents=documents)
        retrieval_context = [
            RetrievedDocument(id=ids[j], content=documents[j], metadata=metadatas[j] or {})
            for j in order
        ]
        return retrieval_context