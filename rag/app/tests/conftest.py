from datetime import datetime
from pathlib import Path

from pytest import fixture

from app import settings
from app.domain.ingestion import IngestionCore
from app.infrastructure.chroma import (
    create_chroma_collection,
    delete_chroma_collection,
)
from app.infrastructure.knowledge_base_repository import KnowledgeBaseRepository
from app.infrastructure.llm import LLMEmbedder, LLMInference
from app.settings import (
    LLM_API_URL,
    OLLAMA_EMBEDDING_MODEL,
    OLLAMA_INFERENCE_MODEL
)
from app.extractor import TextExtractor
from app.tests.latency import timer
from app.tests.retrieval_datasets import get_dataset

COLLECTION_NAME = "test_embedding"

SEED_DOCUMENTS = {
    "energy": {
        "filename": "energy.txt",
        "source_id": "seed-energy",
        "tags": "energy",
        "text": "\n\n".join(
            [
                "La centrale solaire de Marville a une capacité installée de 48 mégawatts et alimente environ 21 000 foyers. "
                "Elle a été mise en service en mars 2023 après dix-huit mois de travaux sur un ancien site industriel. "
                "Les panneaux sont orientés plein sud avec une inclinaison de vingt-cinq degrés pour maximiser la production annuelle. "
                "Chaque rangée de panneaux est équipée d'un système de suivi qui ajuste l'angle selon la position du soleil. "
                "Le site comprend aussi un poste de transformation qui élève la tension avant l'injection sur le réseau régional."
            ]
            + [
                f"Section {i} : la production de la centrale solaire de Marville varie selon la saison. "
                "En été, le facteur de charge dépasse vingt-sept pour cent, alors qu'il tombe sous dix pour cent en décembre. "
                "Une équipe de six techniciens assure la maintenance préventive des onduleurs, le nettoyage des panneaux "
                "et la surveillance à distance des performances de chaque chaîne photovoltaïque installée sur le site. "
                "Les données de production sont transmises toutes les cinq minutes à la salle de supervision régionale."
                for i in range(2, 6)
            ]
        ),
    },
    "logistics": {
        "filename": "logistics.txt",
        "source_id": "seed-logistics",
        "tags": "logistics",
        "text": "\n\n".join(
            [
                "L'entrepôt de Roubaix gère 1 200 palettes par jour avec une équipe de quarante-cinq préparateurs de commandes. "
                "Il est ouvert du lundi au samedi et dispose de douze quais de chargement équipés de niveleurs hydrauliques. "
                "Le stock est organisé par zones : produits secs, produits frais et produits volumineux. "
                "Un système de gestion d'entrepôt attribue chaque mission de préparation au chariot le plus proche. "
                "Le taux d'erreur de préparation est inférieur à zéro virgule trois pour cent sur les douze derniers mois."
            ]
            + [
                f"Chapitre {i} : les tournées de livraison au départ de Roubaix sont planifiées chaque soir pour le lendemain. "
                "Les camions partent entre cinq et sept heures du matin et desservent en moyenne vingt-deux clients par tournée. "
                "Le taux de livraison à l'heure atteint quatre-vingt-quatorze pour cent grâce à l'optimisation des itinéraires "
                "et à la surveillance en temps réel du trafic routier par l'équipe d'exploitation du transport régional."
                for i in range(2, 6)
            ]
        ),
    },
}


@fixture(autouse=True)
def disable_reranker(monkeypatch):
    """The cross-encoder is slow on CPU: keep the vector-search order in tests."""
    monkeypatch.setattr(settings, "RERANK_ENABLED", False)


@fixture
async def chroma_collection():
    try:
        await delete_chroma_collection(COLLECTION_NAME)  # leftover from an interrupted run
    except Exception:
        pass
    collection = await create_chroma_collection(collection_name=COLLECTION_NAME)
    yield collection
    await delete_chroma_collection(COLLECTION_NAME)


@fixture
def get_repository(chroma_collection):
    return KnowledgeBaseRepository(collection=chroma_collection)

@fixture
def get_llm_embedder():
    return LLMEmbedder(model_name=OLLAMA_EMBEDDING_MODEL, base_url=LLM_API_URL)
    
@fixture
async def seeded_sources(get_repository, get_llm_embedder):
    """Ingest the SEED_DOCUMENTS (real Ollama embeddings) into the real test collection."""
    ingestion = IngestionCore(
        embedder=get_llm_embedder
    )
    sources = {}
    for name, doc in SEED_DOCUMENTS.items():
        source = await ingestion.ingest(
            text=doc["text"],
            filename=doc["filename"],
            metadatas={
                "source": doc["filename"],
                "source_id": doc["source_id"],
                "tags": doc["tags"],
            },
        )
        await get_repository.add_entry(source)
        sources[name] = source
    return sources

@fixture
def retrieval_dataset():
    """Dataset selected by the RETRIEVAL_DATASET env var (tuning | final)."""
    return get_dataset()


@fixture
async def seed_retrieval_documents(get_repository, get_llm_embedder, retrieval_dataset):
    """Ingest the selected dataset and return per-document latencies (seconds).

    - "ingest": chunking + embedding (IngestionCore.ingest)
    - "store": write to the vector store (repository.add_entry)
    """
    ingestion = IngestionCore(
        embedder=get_llm_embedder
    )
    latencies = {"ingest": [], "store": []}
    for doc in retrieval_dataset["documents"]:
        metadatas = {
            "source_id": doc["id"]
        }
        filename = f"{doc['id']}.txt"
        text = doc["text"]
        with timer(latencies["ingest"]):
            source = await ingestion.ingest(text=text, filename=filename, metadatas=metadatas)
        with timer(latencies["store"]):
            await get_repository.add_entry(source)
    return latencies

class MockKnowledgeBaseRepository:
    def add_entry(self, *args, **kwargs):
        raise NotImplementedError

    def query(self, *args, **kwargs):
        raise NotImplementedError


def get_bad_repository():
    return MockKnowledgeBaseRepository()


def get_bad_llm_inferrer():
    return LLMInference(model_name=OLLAMA_INFERENCE_MODEL, base_url="http://localhost:29929")


def get_bad_llm_embedded():
    return LLMEmbedder(model_name=OLLAMA_EMBEDDING_MODEL, base_url="http://localhost:29929")
