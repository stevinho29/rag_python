import json
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from time import time
from typing import Annotated, Any, Literal

from chromadb.api.async_client import AsyncCollection
from fastapi import (
    Body,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError, model_validator

from app.chunk import get_chunks
from app.cross_encoder import rerank
from app.domain.retrieval import Retrieval
from app.entities import RetrievedDocument, Source
from app.exceptions import ExtractionError, NotFound, UnsupportedContentType
from app.extractor import TextExtractor
from app.hash import hash_file
from app.domain.ingestion import IngestionCore
from app.infrastructure.chroma import (
    get_knowledge_base_collection,
    init_chroma_collection,
    migrate_chroma_collection_data,
)
from app.infrastructure.knowledge_base_repository import KnowledgeBaseRepository
from app.infrastructure.llm import LLMEmbedder, LLMInference
from app.logging import setup_logging
from app.settings import (
    SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_BAAI,
    SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_GOOGLE,
    SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_QWEN,
    normalize_embedding_model,
    OLLAMA_EMBEDDING_MODEL_QWEN,
    OLLAMA_INFERENCE_MODEL_QWEN,
    LLM_API_URL
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    await init_chroma_collection()
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # port Vite par défaut
    allow_methods=["*"],
    allow_headers=["*"],
)


class GetSource(BaseModel):
    metadatas: dict[str, str | dict[str, Any] | list[dict[str, Any]]] | None = None
    contains: str | None = None
    semantic: list[str] | None = [""]
    rerank: bool | None = True
    top_k: int = 5

    @model_validator(mode="after")
    def validate(self):
        if not self.metadatas:
            self.metadatas = None
        if not self.contains:
            self.contains = None
        if not self.semantic or self.semantic == [""]:
            self.semantic = [""]
        return self


class PostMigrate(BaseModel):
    old_model: Literal[
        f"{SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_BAAI}",
        f"{SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_GOOGLE}",
        f"{SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_QWEN}",
    ]
    new_model: Literal[
        f"{SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_BAAI}",
        f"{SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_GOOGLE}",
        f"{SENTENCE_TRANSFORMERS_EMBEDDING_MODEL_QWEN}",
    ]


class PostExplain(BaseModel):
    query: str
    top_k: int = 5


class GetExplain(BaseModel):
    answer: str


class Metadata(BaseModel):
    tags: str | list[str] | float | None = None
    source: str
    source_id: str


class PostSource(BaseModel):
    metadatas: Metadata


def get_extractor() -> TextExtractor:
    return TextExtractor()


def get_llm_completion() -> LLMInference:
    return LLMInference(model_name=OLLAMA_INFERENCE_MODEL_QWEN, base_url=LLM_API_URL)


def get_llm_embedder() -> LLMEmbedder:
    return LLMEmbedder(model_name=OLLAMA_EMBEDDING_MODEL_QWEN, base_url=LLM_API_URL)


def get_knowledge_base_repository(
    collection: Annotated[AsyncCollection, Depends(get_knowledge_base_collection)],
):
    return KnowledgeBaseRepository(collection=collection)


@app.post("/explain")
async def explain(
    body: Annotated[PostExplain, Body()],
    llm: Annotated[LLMInference, Depends(get_llm_completion)],
    knowledge_base_repo: Annotated[
        KnowledgeBaseRepository, Depends(get_knowledge_base_repository)
    ],
):
    # Log the incoming request
    logger.info(f"Received explain request: {body.query}")

    retrieval_context = await Retrieval(
        knowledge_repo=knowledge_base_repo
    ).get_retrieval_context(query=body.query, top_k=body.top_k)

    answer = await llm.get_completion(body.query, retrieval_context)

    # Log the generated answer
    logger.info(f"Generated answer: {answer}")

    return GetExplain(answer=answer)


@app.post("/upload", response_model=Source)
async def upload_source(
    file: Annotated[UploadFile, File()],
    llm_embedder: Annotated[LLMEmbedder, Depends(get_llm_embedder)],
    knowledge_base_repo: Annotated[
        KnowledgeBaseRepository, Depends(get_knowledge_base_repository)
    ],
    extractor: Annotated[TextExtractor, Depends(get_extractor)],
    metadatas: Annotated[
        str, Form(description='JSON string, e.g. {"author": ["John Doe"]}')
    ] = "{}",
):
    try:
        body = PostSource(metadatas=json.loads(metadatas))
    except (json.JSONDecodeError, ValidationError) as e:
        raise HTTPException(status_code=422, detail=f"Invalid metadatas: {e}")

    # Log the incoming request
    logger.info(f"Received file upload request: {file.filename}")

    try:
        text = extractor.extract(await file.read(), file.content_type)
    except UnsupportedContentType as e:
        raise HTTPException(status_code=415, detail=str(e))
    except ExtractionError as e:
        raise HTTPException(status_code=422, detail=str(e))

    source = await IngestionCore(embedder=llm_embedder).ingest(
        text=text,
        filename=file.filename,
        metadatas=body.metadatas.model_dump(exclude_none=True),
    )

    start = time()
    await knowledge_base_repo.add_entry(source)
    end = time()
    logger.info(f"took {end - start} secondes for database insertion")

    return source


@app.post("/sources", response_model=Source)
async def get_sources(
    body: Annotated[GetSource, Body()],
    knowledge_base_repo: Annotated[
        KnowledgeBaseRepository, Depends(get_knowledge_base_repository)
    ],
):
    # Log the incoming request
    logger.info("Received request for sources")
    logger.info(f"Request body: {body}")
    # Here you would implement the logic to retrieve sources.
    # For demonstration purposes, we'll return a static list of sources.
    sources = await knowledge_base_repo.query(
        texts=body.semantic,
        contains=body.contains,
        metadatas=body.metadatas,
        top_k=body.top_k,
    )

    if body.rerank:
        for i, query in enumerate(body.semantic):
            order = rerank(query=query, documents=[sources.documents[i]])
            sources.documents[i] = [sources.documents[i][j] for j in order]
            sources.ids[i] = [sources.ids[i][j] for j in order]
            if sources.embeddings:
                sources.embeddings[i] = [sources.embeddings[i][j] for j in order]
            if sources.metadatas:
                sources.metadatas[i] = [sources.metadatas[i][j] for j in order]
            if sources.distances:
                sources.distances[i] = [sources.distances[i][j] for j in order]
    return sources


@app.get("/sources/{source_id}", response_model=Source)
async def get_source(
    source_id: str,
    knowledge_base_repo: Annotated[
        KnowledgeBaseRepository, Depends(get_knowledge_base_repository)
    ],
):
    # Log the incoming request
    logger.info(f"Received request for source with ID: {source_id}")

    # Here you would implement the logic to retrieve a specific source by its ID.
    # For demonstration purposes, we'll return a static response.
    source = await knowledge_base_repo.get_by_id(source_id)

    # Log the retrieved source
    logger.info(f"Retrieved source: {source}")

    return source


@app.post("/migrate")
async def migrate(body: Annotated[PostMigrate, Body()]):

    old_collection_name = f"knowledge_base_{normalize_embedding_model(body.old_model)}"
    new_collection_name = f"knowledge_base_{normalize_embedding_model(body.new_model)}"

    if old_collection_name == new_collection_name:
        logger.info("collection for this model already exist")
        return JSONResponse(
            status_code=409,
            content={"message": "collection for this model already exist"},
        )
    else:
        start = time()
        await migrate_chroma_collection_data(
            old_collection_name=old_collection_name,
            new_collection_name=new_collection_name,
        )
        end = time()
        logger.info(f"took {end - start} secondes for collection migration")
        return JSONResponse(
            status_code=200, content={"message": "migration executed with success"}
        )


@app.exception_handler(NotFound)
async def not_found_handler(request: Request, exc: NotFound) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc) or "Not found"})


@app.exception_handler(Exception)
async def generic_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(f"Unexpected error: {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
