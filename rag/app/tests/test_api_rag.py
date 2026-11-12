import json

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

import app.main as main_module
from app.infrastructure.chroma import get_knowledge_base_collection
from app.infrastructure.llm import LLMEmbedder
from app.main import app
from app.settings import LLM_API_URL, OLLAMA_EMBEDDING_MODEL_QWEN
from app.tests.conftest import (
    SEED_DOCUMENTS,
    get_bad_llm_embedded,
    get_bad_llm_inferrer,
    get_bad_repository,
)

EMBEDDING_DIMENSION = 1024


@pytest.fixture
async def client(chroma_collection):
    """HTTP client on the app, wired on the real test collection (chroma + ollama)."""

    async def collection_override():
        yield chroma_collection

    app.dependency_overrides[get_knowledge_base_collection] = collection_override
    # unhandled errors must come back as 500 responses, not be re-raised
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client
    app.dependency_overrides.clear()


async def upload(client, text: str, filename: str, metadatas: dict, content_type="text/plain"):
    return await client.post(
        "/upload",
        files={"file": (filename, text.encode(), content_type)},
        data={"metadatas": json.dumps(metadatas)},
    )


class TestAPIRag:
    # --- POST /explain -------------------------------------------------

    async def test_post_explain_ok(self, client, seeded_sources):
        response = await client.post(
            "/explain",
            json={"query": "Quelle est la capacité de la centrale solaire de Marville ?", "top_k": 3},
        )
        assert response.status_code == 200
        answer = response.json()["answer"]
        assert isinstance(answer, str) and answer.strip()
        assert "<think>" not in answer

    async def test_post_explain_bad_request(self, client):
        response = await client.post("/explain", json={"top_k": 2})  # query missing
        assert response.status_code == 422

    async def test_post_explain_internal_error(self, client, seeded_sources):
        app.dependency_overrides[main_module.get_llm_completion] = get_bad_llm_inferrer
        response = await client.post("/explain", json={"query": "capacité ?", "top_k": 3})
        assert response.status_code == 500
        assert response.json() == {"detail": "Internal server error"}

    # --- POST /upload --------------------------------------------------

    async def test_post_upload_ok(self, client, chroma_collection):
        doc = SEED_DOCUMENTS["energy"]
        metadatas = {"source": doc["filename"], "source_id": "upload-1", "tags": "energy"}

        response = await upload(client, doc["text"], doc["filename"], metadatas)

        assert response.status_code == 200
        returned = response.json()
        assert len(returned["ids"]) >= 2  # long enough text: several chunks

        # what ended up in the database
        stored = await chroma_collection.get(
            where={"source_id": "upload-1"},
            include=["embeddings", "documents", "metadatas"],
        )
        assert sorted(stored["ids"]) == sorted(returned["ids"])
        assert len(stored["embeddings"]) == len(stored["ids"])
        for chunk, embedding, metadata in zip(
            stored["documents"], stored["embeddings"], stored["metadatas"]
        ):
            assert chunk.strip() and chunk in doc["text"]
            assert len(embedding) == EMBEDDING_DIMENSION
            assert metadata["source"] == doc["filename"]
            assert metadata["source_id"] == "upload-1"
            assert metadata["tags"] == "energy"
            assert metadata["filename"] == doc["filename"]
            assert isinstance(metadata["date"], str)
            assert isinstance(metadata["timestamp"], float)

        # the stored vectors are the ones given by ollama for the same chunks
        embedder = LLMEmbedder(model_name=OLLAMA_EMBEDDING_MODEL_QWEN, base_url=LLM_API_URL)
        ollama_embeddings = await embedder.get_embeddings(stored["documents"])
        for stored_vector, ollama_vector in zip(stored["embeddings"], ollama_embeddings):
            a, b = np.asarray(stored_vector), np.asarray(ollama_vector)
            assert float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) > 0.999

    async def test_post_upload_replaces_existing_source(self, client, chroma_collection):
        doc = SEED_DOCUMENTS["energy"]
        metadatas = {"source": doc["filename"], "source_id": "upload-1"}
        first = await upload(client, doc["text"], doc["filename"], metadatas)
        second = await upload(client, doc["text"], doc["filename"], metadatas)
        assert first.status_code == second.status_code == 200
        stored = await chroma_collection.get(where={"source_id": "upload-1"})
        assert len(stored["ids"]) == len(second.json()["ids"])

    async def test_post_upload_bad_request(self, client):
        # source_id missing in the metadatas
        response = await upload(client, "hello", "doc.txt", {"source": "doc.txt"})
        assert response.status_code == 422
        # not a valid json
        response = await client.post(
            "/upload",
            files={"file": ("doc.txt", b"hello", "text/plain")},
            data={"metadatas": "{not json"},
        )
        assert response.status_code == 422
        # unsupported content type
        response = await upload(
            client, "hello", "doc.png", {"source": "doc.png", "source_id": "x"}, "image/png"
        )
        assert response.status_code == 415

    async def test_post_upload_internal_error(self, client, chroma_collection):
        app.dependency_overrides[main_module.get_llm_embedder] = get_bad_llm_embedded
        response = await upload(
            client, "hello world", "doc.txt", {"source": "doc.txt", "source_id": "bad-embedder"}
        )
        assert response.status_code == 500
        assert response.json() == {"detail": "Internal server error"}
        assert (await chroma_collection.get(where={"source_id": "bad-embedder"}))["ids"] == []

    # --- ingestion then retrieval by metadata --------------------------

    async def test_upload_then_get_sources_by_metadata(self, client):
        for name, doc in SEED_DOCUMENTS.items():
            metadatas = {"source": doc["filename"], "source_id": doc["source_id"], "tags": doc["tags"]}
            response = await upload(client, doc["text"], doc["filename"], metadatas)
            assert response.status_code == 200, name

        by_tag = await client.post(
            "/sources",
            json={"semantic": ["capacité de production"], "metadatas": {"tags": "logistics"}, "top_k": 20},
        )
        assert by_tag.status_code == 200
        body = by_tag.json()
        assert len(body["ids"][0]) >= 2
        assert {m["tags"] for m in body["metadatas"][0]} == {"logistics"}
        assert {m["source_id"] for m in body["metadatas"][0]} == {SEED_DOCUMENTS["logistics"]["source_id"]}

        by_source_id = await client.post(
            "/sources",
            json={"metadatas": {"source_id": SEED_DOCUMENTS["energy"]["source_id"]}, "top_k": 20},
        )
        assert by_source_id.status_code == 200
        metadatas = by_source_id.json()["metadatas"][0]
        assert metadatas and {m["source_id"] for m in metadatas} == {SEED_DOCUMENTS["energy"]["source_id"]}

    # --- POST /sources -------------------------------------------------

    async def test_get_sources_ok(self, client, seeded_sources):
        response = await client.post(
            "/sources", json={"semantic": ["centrale solaire de Marville"], "top_k": 3}
        )
        assert response.status_code == 200
        body = response.json()
        assert len(body["ids"][0]) == 3
        assert len(body["documents"][0]) == len(body["metadatas"][0]) == 3
        assert body["distances"][0] == sorted(body["distances"][0])
        # the solar plant question must come from the energy document
        assert body["metadatas"][0][0]["source_id"] == SEED_DOCUMENTS["energy"]["source_id"]

    async def test_get_sources_bad_request(self, client):
        response = await client.post("/sources", json={"top_k": "not-a-number"})
        assert response.status_code == 422

    async def test_get_sources_internal_error(self, client):
        app.dependency_overrides[main_module.get_knowledge_base_repository] = get_bad_repository
        response = await client.post("/sources", json={"semantic": ["chunk"]})
        assert response.status_code == 500
        assert response.json() == {"detail": "Internal server error"}

    async def test_get_sources_not_found(self, client, seeded_sources):
        # a search with no match is not an error: 200 with empty results
        response = await client.post(
            "/sources", json={"metadatas": {"source_id": "unknown"}, "semantic": ["x"]}
        )
        assert response.status_code == 200
        assert response.json()["ids"] == [[]]

    # --- GET /sources/{source_id} --------------------------------------

    async def test_get_source_by_id_ok(self, client, seeded_sources):
        chunk_id = seeded_sources["energy"].ids[0]
        response = await client.get(f"/sources/{chunk_id}")
        assert response.status_code == 200
        body = response.json()
        assert body["ids"] == [chunk_id]
        assert body["documents"] == [seeded_sources["energy"].documents[0]]
        assert body["metadatas"][0]["source_id"] == SEED_DOCUMENTS["energy"]["source_id"]

    @pytest.mark.skip(reason="GET /sources/{source_id} does no input validation: "
                             "any string is a valid id, so there is no 400/422 case")
    async def test_get_source_by_id_bad_request(self, client):
        pass

    async def test_get_source_by_id_not_found(self, client, seeded_sources):
        response = await client.get("/sources/unknown-id")
        assert response.status_code == 404

    async def test_get_source_by_id_internal_error(self, client):
        app.dependency_overrides[main_module.get_knowledge_base_repository] = get_bad_repository
        response = await client.get("/sources/anything")
        assert response.status_code == 500
        assert response.json() == {"detail": "Internal server error"}
