"""Deterministic overlap-aware document chunker for RAG ingestion."""

import re


def chunk_text(text: str, chunk_size: int = 480, chunk_overlap: int = 80) -> list[str]:
    """Split text into overlapping chunks preferring paragraph and sentence boundaries."""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    total_len = len(normalized)

    while start < total_len:
        end = min(start + chunk_size, total_len)
        if end < total_len:
            # Prefer breaking cleanly on paragraph, newline, sentence, or whitespace boundary
            window = normalized[start:end]
            split_idx = -1
            for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                candidate = window.rfind(sep)
                if candidate > int(chunk_size * 0.45):
                    split_idx = candidate + len(sep)
                    break
            if split_idx > 0:
                end = start + split_idx

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break
        next_start = max(start + 1, end - chunk_overlap)
        start = next_start

    return chunks
