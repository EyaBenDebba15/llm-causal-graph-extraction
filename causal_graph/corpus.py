"""Load PDF or text documents and split them into overlapping chunks."""
from pathlib import Path

from . import config


def read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages).strip()
    return path.read_text(encoding="utf-8").strip()


def chunk_text(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Cut at a sentence end when there is one in the second half of the chunk."""
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        if end < len(text):
            last_period = text.rfind(".", start, end)
            if last_period > start + size // 2:
                end = last_period + 1
        chunks.append(text[start:end].strip())
        start = end - overlap
    return [c for c in chunks if len(c) > 50]


def load_corpus(path: Path) -> dict[str, str]:
    """Return {chunk_id: text} for one document or every document of a folder."""
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.suffix.lower() in {".pdf", ".txt"})
    return {
        f"{f.stem}_chunk_{i}": chunk
        for f in files
        for i, chunk in enumerate(chunk_text(read_document(f)))
    }
