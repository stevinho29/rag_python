import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer
from app.settings import BGE_MAX_TOKENS, EMBEDDING_MODEL, BASE_DIR, CHUNK_SIZE

logger = logging.getLogger(__name__)


def get_tokenizer() -> AutoTokenizer:
    """Load the tokenizer from the specified path or download it if not available."""
    path_to_model = BASE_DIR / "models" / EMBEDDING_MODEL
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=path_to_model
        )
    except OSError:
        logger.error(
            f"Failed to load tokenizer from {path_to_model}, downloading instead"
        )
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=EMBEDDING_MODEL
        )
        tokenizer.save_pretrained(path_to_model)
    return tokenizer


def get_chunks(text: str) -> list[str]:
    """Split the input text into chunks based on the BGE_MAX_TOKENS setting."""
    tokenizer = get_tokenizer()
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=CHUNK_SIZE, chunk_overlap=30
    )
    chunks = splitter.split_text(text)
    logger.info(f"Text split into {len(chunks)} chunks.")
    return chunks
