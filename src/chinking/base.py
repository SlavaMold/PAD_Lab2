from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    section_path: tuple[str, ...] = ()


def trimmed_span(text: str, start: int, end: int, section_path=()) -> Span | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return Span(start, end, tuple(section_path)) if start < end else None


def attach_title(text: str, spans: list[Span], title: str) -> list[Span]:
    """Отдельное название прикрепляется к первому содержательному блоку."""
    if len(spans) > 1 and text[spans[0].start:spans[0].end].strip() == title.strip():
        return [replace(spans[1], start=spans[0].start), *spans[2:]]
    return spans
