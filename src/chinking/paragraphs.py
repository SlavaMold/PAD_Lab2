import re

from .base import Span, attach_title, trimmed_span


def split(text: str, *, title: str = "", **_) -> list[Span]:
    """Один чанк на абзац, отделённый пустой строкой; списки сохраняются целиком."""
    spans = []
    start = 0
    for separator in re.finditer(r"\n[ \t]*\n(?:[ \t]*\n)*", text):
        span = trimmed_span(text, start, separator.start())
        if span:
            spans.append(span)
        start = separator.end()
    final = trimmed_span(text, start, len(text))
    if final:
        spans.append(final)
    return attach_title(text, spans, title)
