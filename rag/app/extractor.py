import io
from collections.abc import Callable

from docx import Document
from pypdf import PdfReader

from app.exceptions import ExtractionError, UnsupportedContentType


class TextExtractor:
    """Extracts raw text from uploaded files, dispatching on content type."""

    def __init__(self) -> None:
        self._extractors: dict[str, Callable[[bytes], str]] = {
            "text/plain": self._from_text,
            "text/markdown": self._from_text,
            "application/pdf": self._from_pdf,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document": self._from_docx,
        }

    @property
    def supported_content_types(self) -> list[str]:
        return list(self._extractors)

    def extract(self, content: bytes, content_type: str | None) -> str:
        # strip parameters, e.g. "text/plain; charset=utf-8"
        mime = (content_type or "").split(";")[0].strip().lower()
        extractor = self._extractors.get(mime)
        if extractor is None:
            raise UnsupportedContentType(
                f"Unsupported content type '{mime}'. Supported: {', '.join(self.supported_content_types)}"
            )
        try:
            return extractor(content)
        except Exception as e:
            raise ExtractionError(f"Could not extract text from {mime} file: {e}") from e

    @staticmethod
    def _from_text(content: bytes) -> str:
        return content.decode("utf-8")

    @staticmethod
    def _from_pdf(content: bytes) -> str:
        reader = PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    @staticmethod
    def _from_docx(content: bytes) -> str:
        return "\n".join(p.text for p in Document(io.BytesIO(content)).paragraphs)
