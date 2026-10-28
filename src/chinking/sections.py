import re

from .base import Span, attach_title, trimmed_span


def split(text: str, *, title: str = "", **_) -> list[Span]:
    """Границы Markdown-заголовков; вложенность сохраняется в section_path."""
    headings = list(re.finditer(r"^(#{1,6})[ \t]+([^\n]+)", text, re.MULTILINE))
    if not headings:
        span = trimmed_span(text, 0, len(text))
        return [span] if span else []
    spans = []
    preface = trimmed_span(text, 0, headings[0].start())
    if preface:
        spans.append(preface)
    stack = []
    for index, heading in enumerate(headings):
        level = len(heading.group(1))
        name = re.sub(r"\s+#+\s*$", "", heading.group(2)).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, name))
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        span = trimmed_span(text, heading.start(), end, [name for _, name in stack])
        if span:
            spans.append(span)
    return attach_title(text, spans, title)
