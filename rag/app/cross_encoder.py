import logging
from functools import lru_cache

from sentence_transformers import CrossEncoder
from app import settings
from app.settings import BASE_DIR
RERANKER_MODEL = "BAAI/bge-reranker-large"

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_encoder() -> CrossEncoder:
    path_to_model = BASE_DIR / "models" / RERANKER_MODEL
    if path_to_model.exists():
        return CrossEncoder(model_name_or_path=str(path_to_model))

    logger.info(
        f"{RERANKER_MODEL} doesn't exist in path {path_to_model}, "
        "downloading it from the Hugging Face Hub"
    )
    encoder = CrossEncoder(model_name_or_path=RERANKER_MODEL)
    path_to_model.parent.mkdir(parents=True, exist_ok=True)
    encoder.save(str(path_to_model))
    logger.info(f"{RERANKER_MODEL} saved in {path_to_model}")
    return encoder

def rerank(query: str, documents:list[list[str]]) -> list[int]:
    docs = documents[0]
    if not settings.RERANK_ENABLED:
        return list(range(len(docs)))

    model = get_encoder()

    pairs = [[query, doc] for doc in docs]
    scores = model.predict(pairs)
    reranked_results = sorted(
        zip(docs, scores), 
        key=lambda x: x[1], 
        reverse=True
    )

    order = sorted(
            range(len(docs)),
            key=lambda i: scores[i], 
            reverse=True
    )
    # 7. Afficher les résultats ré-ordonnés
    print(f"Requête : {query}\n")
    print("--- Documents triés par le Reranker ---")
    for doc, score in reranked_results:
        print(self_score := f"Score: {score:.4f} | {doc}")
    return order


def get_docs_reranked(query: str, documents:list[list[str]]) -> list[str]:
    docs = documents[0]
        
    model = get_encoder()

    pairs = [[query, doc] for doc in docs]
    scores = model.predict(pairs)
    reranked_docs = sorted(
        docs, 
        key=lambda i: scores[i], 
        reverse=True
    )
    return reranked_docs