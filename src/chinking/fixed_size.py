from .base import Span


def split(text: str, *, chunk_size: int, **_) -> list[Span]:
    """Непересекающиеся окна; последний чанк может быть короче."""
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size должен быть положительным целым числом")
    return [Span(start, min(start + chunk_size, len(text)))
            for start in range(0, len(text), chunk_size)
            if text[start:start + chunk_size].strip()]
