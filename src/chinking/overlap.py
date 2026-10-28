from .base import Span


def split(text: str, *, chunk_size: int, chunk_overlap: int, **_) -> list[Span]:
    """Окна с шагом chunk_size - chunk_overlap, без лишнего окна в конце."""
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size должен быть положительным целым числом")
    if type(chunk_overlap) is not int or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("overlap должен быть от 0 до chunk_size - 1")
    spans = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if text[start:end].strip():
            spans.append(Span(start, end))
        if end == len(text):
            break
        start += chunk_size - chunk_overlap
    return spans
