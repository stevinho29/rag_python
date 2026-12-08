import os
from pathlib import Path

import pytest
from app.tests.judge import Judge
from app.tests.latency import format_summary, summarize, timer
from app.tests.rag_question_dataset import RAG_QUESTIONS
from app.settings import (
    OLLAMA_EMBEDDING_MODEL,
    OLLAMA_INFERENCE_MODEL,
    LLM_API_URL,
)
from app.infrastructure.knowledge_base_repository import KnowledgeBaseRepository
from app.infrastructure.llm import LLMEmbedder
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

from app.entities import RetrievedDocument


EMBEDDING_MODEL_NAME = OLLAMA_EMBEDDING_MODEL
INFERENCE_MODEL_NAME = OLLAMA_INFERENCE_MODEL

# Paramètres et seuils : à déterminer avec RETRIEVAL_DATASET=tuning
# (test_eval_best_distance_max), puis à figer ici / via l'environnement
# avant de mesurer les performances finales avec RETRIEVAL_DATASET=final.
DISTANCE_MAX = float(os.getenv("RETRIEVAL_DISTANCE_MAX", "0.5"))
MIN_RECALL = float(os.getenv("RETRIEVAL_MIN_RECALL", "0.85"))
MIN_MRR = float(os.getenv("RETRIEVAL_MIN_MRR", "0.8"))
MIN_PRECISION = float(os.getenv("RETRIEVAL_MIN_PRECISION", "0.8"))
MIN_F1 = float(os.getenv("RETRIEVAL_MIN_F1", "0.8"))
MIN_BEST_SCORE = float(os.getenv("RETRIEVAL_MIN_BEST_SCORE", "0.8"))
# Seuils de latence (secondes) : optionnels, aucune assertion si non définis.
MAX_INGESTION_MEAN_S = os.getenv("RETRIEVAL_MAX_INGESTION_MEAN_S")
MAX_RETRIEVAL_P95_S = os.getenv("RETRIEVAL_MAX_RETRIEVAL_P95_S")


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
            "tags": "energy",
            "source_id": "rag_retrieval_test_document",
        }
        text = self.setup_text(filename=filename)
        source = await self.setup_sources(
            text=text, filename=filename, metadatas=metadatas
        )
        await repo.add_entry(entry=source)

    async def get_context(self, query: str, repo: KnowledgeBaseRepository, embedder: LLMEmbedder) -> list[str]:
        retrieval_context = await Retrieval(
            knowledge_repo=repo,
            embedder=embedder
        ).get_retrieval_context(query=query, top_k=3)

        return [doc.content for doc in retrieval_context]

    async def get_retrieved_documents(self, query: str, repo: KnowledgeBaseRepository, embedder: LLMEmbedder, distance_max: float) -> list[RetrievedDocument]:
        documents = await Retrieval(
            knowledge_repo=repo,
            embedder=embedder
        ).get_retrieval_context(query=query, top_k=10, distance_max=distance_max)
        return documents
    
    def setup_goldens(self) -> list[Golden]:
        return [
            Golden(
                input=question["question"],
                expected_output=question["expected_output"],
            )
            for question in RAG_QUESTIONS
            if question["type"] == "single-hop"
        ][: int(os.getenv("RAG_TEST_MAX_QUESTIONS", "0")) or None]

    @pytest.mark.skip
    async def test_contextual_retrieval_metrics(self, get_repository, get_llm_embedder):
        await self.setup_documents(get_repository)
        judge = Judge(model=INFERENCE_MODEL_NAME)

        test_cases = []
        for golden in self.setup_goldens():
            retrieval_context = await self.get_context(
                golden.input, get_repository, get_llm_embedder
            )
            test_cases.append(
                LLMTestCase(
                    input=golden.input,
                    actual_output="non utilisé",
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
        print(result.test_results)
        assert len(result.test_results) == len(test_cases)

    async def get_metrics(self, questions, get_repository, get_llm_embedder, distance_max: float):
        # this test checks the retrieval metrics (mrrs, recalls, precisions) for a set of questions and their relevant documents.
        recalls = []
        precisions = []
        mrrs = []
        latencies = []
        for question in questions:
            with timer(latencies):
                documents = await self.get_retrieved_documents(
                    question["question"], get_repository, get_llm_embedder, distance_max=distance_max
                )
            relevant_ids = set(question["relevant_ids"])
            print(relevant_ids)
            retrieved_ids = [doc.metadata.get("source_id") for doc in documents]
            print(retrieved_ids)
            recall = len(relevant_ids & set(retrieved_ids)) / len(relevant_ids) if relevant_ids else 0
            precision = len(relevant_ids & set(retrieved_ids)) / len(retrieved_ids) if retrieved_ids else 0
            mrr = 0
            for rank, doc_id in enumerate(retrieved_ids, start=1):
                if doc_id in relevant_ids:
                    mrr = 1 / rank
                    break
            mrrs.append(mrr)
            recalls.append(recall)
            precisions.append(precision)
            print(question["question"], recalls[-1], sorted(relevant_ids - set(retrieved_ids)))
        return recalls, precisions, mrrs, latencies

    async def test_retrieval_metrics(self, seed_retrieval_documents, retrieval_dataset, get_repository, get_llm_embedder):
        recalls, precisions, mrrs, retrieval_latencies = await self.get_metrics(
            retrieval_dataset["questions"], get_repository, get_llm_embedder, distance_max=DISTANCE_MAX
        )

        print(recalls)
        print(f"Average recall: {sum(recalls) / len(recalls)}")
        assert sum(recalls) / len(recalls) >= MIN_RECALL, f"Average recall is too low: {sum(recalls) / len(recalls)}"

        print(mrrs)
        print(f"Average MRR: {sum(mrrs) / len(mrrs)}")
        assert sum(mrrs) / len(mrrs) >= MIN_MRR, f"Average MRR is too low: {sum(mrrs) / len(mrrs)}"

        print(precisions)
        print(f"Average precision: {sum(precisions) / len(precisions)}")
        assert sum(precisions) / len(precisions) >= MIN_PRECISION, f"Average precision is too low: {sum(precisions) / len(precisions)}"

        f1_scores, avg_f1 = self.calc_f1_scores(precisions, recalls)
        print(f"F1 scores: {f1_scores}")
        print(f"Average F1 score: {avg_f1}")
        assert avg_f1 >= MIN_F1, f"Average F1 score is too low: {avg_f1}"

        self.report_latencies(seed_retrieval_documents, retrieval_latencies)

    def report_latencies(self, ingestion_latencies: dict[str, list[float]], retrieval_latencies: list[float]):
        # latence d'ingestion (par document) et de retrieval (par question)
        print(format_summary("Ingestion (chunk+embed)", ingestion_latencies["ingest"]))
        print(format_summary("Ingestion (store)", ingestion_latencies["store"]))
        print(format_summary("Retrieval", retrieval_latencies))

        if MAX_INGESTION_MEAN_S is not None:
            mean = summarize(ingestion_latencies["ingest"])["mean"]
            assert mean <= float(MAX_INGESTION_MEAN_S), f"Mean ingestion latency too high: {mean:.3f}s"
        if MAX_RETRIEVAL_P95_S is not None:
            p95 = summarize(retrieval_latencies)["p95"]
            assert p95 <= float(MAX_RETRIEVAL_P95_S), f"Retrieval p95 latency too high: {p95:.3f}s"

    def calc_f1_scores(self, precisions: list[float], recalls: list[float]) -> float:
        if not precisions or not recalls:
            return 0.0
        
        f1_scores = []
        for precision, recall in zip(precisions, recalls):
            if (precision + recall) == 0:
                f1_scores.append(0.0)
            else:
                f1_scores.append(2 * (precision * recall) / (precision + recall))

        return f1_scores, sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    

    async def test_eval_best_distance_max(self, seed_retrieval_documents, retrieval_dataset, get_repository, get_llm_embedder):
        # this test checks the retrieval metrics (mrrs, recalls, precisions) for a set of questions and their relevant documents for different distance_max values.
        distances = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        best_distance = None
        best_score = 0
        avg_recalls = []
        avg_precisions = []
        avg_mrrs = []
        scores = []
        all_latencies = []
        for distance in distances:
            recalls, precisions, mrrs, latencies = await self.get_metrics(retrieval_dataset["questions"], get_repository, get_llm_embedder, distance_max=distance)
            all_latencies.extend(latencies)
            avg_recall = sum(recalls) / len(recalls)
            avg_precision = sum(precisions) / len(precisions)
            avg_mrr = sum(mrrs) / len(mrrs)
            score = (avg_recall + avg_precision + avg_mrr) / 3
            _, avg_f1 = self.calc_f1_scores(precisions, recalls)
            print(f"Distance: {distance}, Average recall: {avg_recall}, Average precision: {avg_precision}, Average F1: {avg_f1}, Average MRR: {avg_mrr}")
            if score > best_score:
                best_score = score
                best_distance = distance
            
            avg_recalls.append(avg_recall)
            avg_precisions.append(avg_precision)
            avg_mrrs.append(avg_mrr)
            scores.append(score)
        print("Average recalls:", avg_recalls)
        print("Average precisions:", avg_precisions)
        print("Average MRRs:", avg_mrrs)
        print("Computed scores(mean of recalls, precisions, MRRs):", scores)
        print(f"Best distance_max: {best_distance}, Best score: {best_score}")
        self.report_latencies(seed_retrieval_documents, all_latencies)
        assert best_score >= MIN_BEST_SCORE, f"Best score is too low: {best_score}"
        