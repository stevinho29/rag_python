import hashlib

from fastapi import UploadFile


def hash_file(text: str) -> str:
    """Generate a SHA256 hash for the provided text."""
    hasher = hashlib.sha256()
    hasher.update(text.encode('utf-8'))
    return hasher.hexdigest()

async def hash_file_chunked(file: UploadFile, chunk_size: int = 8192) -> str:
    """Generate a SHA256 hash for the provided file in chunks."""
    hasher = hashlib.sha256()
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        hasher.update(chunk)
    # Reset the file pointer to the beginning after reading
    await file.seek(0)
    return hasher.hexdigest()