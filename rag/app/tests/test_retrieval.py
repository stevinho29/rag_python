import os
from pathlib import Path
from app.tests.judge import Judge
from app.tests.rag_question_dataset import RAG_QUESTIONS
from app.settings import (
    SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_QWEN,
    OLLAMA_EMBEDDING_MODEL_QWEN,
    OLLAMA_INFERENCE_MODEL_QWEN,
    LLM_API_URL,
    normalize_embedding_model,
)
from app.infrastructure.knowledge_base_repository import KnowledgeBaseRepository
from app.infrastructure.llm import LLMInference, LLMEmbedder
from app.extractor import TextExtractor
from app.domain.ingestion import IngestionCore
from app.domain.retrieval import Retrieval

from deepeval import evaluate
from deepeval.dataset import Golden
from deepeval.evaluate.configs import AsyncConfig
from deepeval.metrics import (
    ContextualRelevancyMetric,
    ContextualRecallMetric,
)
from deepeval.test_case import LLMTestCase
from datetime import datetime


SENTENCE_TRANSFORMER_EMBEDDING_MODEL_NAME = SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_QWEN
EMBEDDING_MODEL_NAME = OLLAMA_EMBEDDING_MODEL_QWEN
INFERENCE_MODEL_NAME = OLLAMA_INFERENCE_MODEL_QWEN


class TestRetrieval:
    def setup_text(self, filename: str):
        content = (Path(__file__).parent / filename).read_bytes()
        return TextExtractor().extract(content, "application/pdf")

    async def setup_sources(self, text: str, filename: str, metadatas: dict):
        return await IngestionCore(
            embedder=LLMEmbedder(model_name=EMBEDDING_MODEL_NAME, base_url=LLM_API_URL)
        ).ingest(text=text, filename=filename, metadatas=metadatas)

    async def setup_documents(self, repo: KnowledgeBaseRepository):
        filename = "rag_retrieval_test_document.pdf"
        metadatas = {
            "filename": filename,
            "date": datetime.now().date().isoformat(),
            "timestamp": datetime.now().timestamp(),
            "tags": "energy",
        }
        text = self.setup_text(filename=filename)
        source = await self.setup_sources(
            text=text, filename=filename, metadatas=metadatas
        )
        await repo.add_entry(entry=source)

    async def get_answer_and_context(self, query: str, repo: KnowledgeBaseRepository):
        retrieval_context = await Retrieval(
            knowledge_repo=repo
        ).get_retrieval_context(query=query, top_k=3)
        answer = await LLMInference(
            model_name=INFERENCE_MODEL_NAME, base_url=LLM_API_URL
        ).get_completion(prompt=query, retrieval_context=retrieval_context)
        return answer, [doc.content for doc in retrieval_context]

    def setup_goldens(self) -> list[Golden]:
        return [
            Golden(
                input=question["question"],
                expected_output=question["expected_output"],
            )
            for question in RAG_QUESTIONS
            if question["type"] == "single-hop"
        ][: int(os.getenv("RAG_TEST_MAX_QUESTIONS", "0")) or None]

    async def test_retrieval_metrics(self, get_repository):
        await self.setup_documents(get_repository)
        judge = Judge(model=INFERENCE_MODEL_NAME)

        test_cases = []
        for golden in self.setup_goldens():
            answer, retrieval_context = await self.get_answer_and_context(
                golden.input, get_repository
            )
            test_cases.append(
                LLMTestCase(
                    input=golden.input,
                    actual_output=answer,
                    expected_output=golden.expected_output,
                    retrieval_context=retrieval_context,
                )
            )

        result = evaluate(
            test_cases=test_cases,
            metrics=[
                ContextualRecallMetric(model=judge),
                ContextualRelevancyMetric(model=judge),
            ],
            async_config=AsyncConfig(run_async=True, max_concurrent=1),
        )
        assert len(result.test_results) == len(test_cases)
