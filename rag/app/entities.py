
from pydantic import BaseModel


class Source(BaseModel):
    ids: list[list[str]] | list[str]
    embeddings: list[list[list[float]]] | list[list[float]] | list[float] | None = None # list of vectors representation of the chunks retrieved by the query
    documents: list[list[str]]| list[str]  | None = None # list of actual text chunks retrieved by the query
    uris: list[list[str|None]] | list[str|None] | None = None
    metadatas: list[list[dict[str, str|float]]] | list[dict[str, str|float]] | None = None
    distances: list[list[float]] | None = None
    included: list[str] | None = None


class RetrievedDocument(BaseModel):
    """A retrieved chunk with its metadata, ready to be given to the LLM as context."""

    id: str
    content: str
    metadata: dict[str, str | float] = {}
