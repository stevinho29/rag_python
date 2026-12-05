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

def rerank(query: str, documents:list[str]) -> list[int]:
    if not settings.RERANK_ENABLED:
        return list(range(len(documents)))

    model = get_encoder()

    pairs = [[query, doc] for doc in documents]
    scores = model.predict(pairs)
    reranked_results = sorted(
        zip(documents, scores), 
        key=lambda x: x[1], 
        reverse=True
    )

    order = sorted(
            range(len(documents)),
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

def filter_results_by_distance(ids:list[str], documents:list[str], metadatas:list[dict], distances:list[float], distance_max: float) -> list[str]:

    index = 0
    for i in range(len(distances)):
        if distances[i] <= distance_max:
            index += 1
        else:
            break
    filtered_docs = documents[:index]
    filtered_metadatas = metadatas[0][:index] if metadatas else [{} for _ in filtered_docs]
    filtered_distances = distances[:index]
    filtered_ids = ids[:index]
    return filtered_ids, filtered_docs, filtered_metadatas, filtered_distances