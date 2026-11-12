

class NotFound(Exception):
    """Exception raised when a requested resource is not found."""


class UnsupportedContentType(Exception):
    """Exception raised when an uploaded file has an unsupported content type."""


class ExtractionError(Exception):
    """Exception raised when text cannot be extracted from a file."""
