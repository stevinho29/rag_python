import logging

from openai import OpenAI
from openai.resources.embeddings import Embeddings
from openai.types import CreateEmbeddingResponse
from app.entities import RetrievedDocument
from app.settings import INFERENCE_MODEL, LLM_API_URL, OLLAMA_EMBEDDING_MODEL_QWEN, OLLAMA_INFERENCE_MODEL_QWEN

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """Tu es un assistant qui répond aux questions en te basant sur le contexte documentaire fourni.

Règles :
- Réponds uniquement à partir des informations présentes dans les documents du contexte récupéré ("Contexte récupéré").
- Si le contexte ne contient pas assez d'informations pour répondre, dis-le clairement plutôt que d'inventer une réponse.
- Chaque document est accompagné de ses métadonnées (source, filename, date, tags...). Cite systématiquement la source de chaque information utilisée, au format "[Document 2 – <source ou filename>]".
- Sois concis et précis, sans reformuler inutilement les documents.
- Ne mélange pas tes connaissances générales avec le contenu du contexte sans le préciser explicitement.
"""

def format_retrieval_context(retrieval_context: list[RetrievedDocument]) -> str:
    """Render the retrieved documents with their metadata so the model can cite its sources."""
    blocks = []
    for i, doc in enumerate(retrieval_context, start=1):
        metadata = "\n".join(f"- {key}: {value}" for key, value in doc.metadata.items())
        blocks.append(
            f"[Document {i}]\nid: {doc.id}\nMétadonnées:\n{metadata or '- (aucune)'}\nContenu:\n{doc.content}"
        )
    return "\n\n".join(blocks)


class LLMInference:
    def __init__(self, model_name:str, base_url: str):
        # Initialize the vLLM completion model here
        self.client = OpenAI(base_url=base_url, api_key="dummy")
        self.model_name = model_name

    async def get_completion(self, prompt: str, retrieval_context: list[RetrievedDocument]) -> str:
        context = format_retrieval_context(retrieval_context) or "(aucun document trouvé)"
        user_content = f"Contexte récupéré :\n\n{context}\n\nQuestion : {prompt}"
        try:
            result = self.client.chat.completions.create(
                model=self.model_name,
                reasoning_effort="none",  # disable qwen3 thinking mode: far fewer tokens to generate
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": user_content,
                    },
                ],
            )
            
            logger.info(f"vLLM response: {result}")
            return result.choices[0].message.content or ""
        except Exception as e:
            logger.error(f"Error during vLLM completion: {e}")
            raise


class LLMEmbedder:

    def __init__(self, model_name:str, base_url:str):
        self.client = OpenAI(base_url=base_url, api_key="dummy")
        self.model_name = model_name

    async def get_embedding(self, text: str) -> list[float]:
        return (await self.get_embeddings([text]))[0]

    async def get_embeddings(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Embed several texts with one request per batch instead of one per text."""
        embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            result: CreateEmbeddingResponse = self.client.embeddings.create(
                model=self.model_name,
                input=texts[i : i + batch_size],
            )
            # the API does not guarantee the response order: sort on the input index
            embeddings.extend(d.embedding for d in sorted(result.data, key=lambda d: d.index))
        logger.info(f"{len(embeddings)} embeddings generated with success")
        return embeddings

