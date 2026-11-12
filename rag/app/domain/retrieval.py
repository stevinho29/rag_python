from app.infrastructure.knowledge_base_repository import KnowledgeBaseRepository
from app.cross_encoder import rerank
from app.entities import RetrievedDocument

class Retrieval:

    def __init__(self, knowledge_repo:KnowledgeBaseRepository):
        self.knowledge_repo = knowledge_repo

    async def get_retrieval_context(self, query: str, top_k: int):
        sources = await self.knowledge_repo.query(texts=[query], top_k=top_k)
        documents, ids = sources.documents[0], sources.ids[0]
        metadatas = sources.metadatas[0] if sources.metadatas else [{} for _ in documents]
    
        order = rerank(query=query, documents=sources.documents)
        retrieval_context = [
            RetrievedDocument(id=ids[j], content=documents[j], metadata=metadatas[j] or {})
            for j in order
        ]
        return retrieval_context