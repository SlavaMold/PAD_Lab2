from src.common.documents import RawDocument, text_hash
from .cleaning import normalize_text, recipe_content, split_sections

PROCESSING_VERSION = 1


class TooShortDocument(ValueError):
    pass


def preprocess_document(document: RawDocument, min_content_chars: int = 50) -> dict:
    title = " ".join(normalize_text(document.title).split())
    text = normalize_text(document.content, web=document.source_type == "web")
    sections, flags = split_sections(text, title, web=document.source_type == "web")
    body = "\n".join(sections.values()).strip()
    if len(body) < min_content_chars:
        raise TooShortDocument("слишком короткий текст")
    flags.extend(document.extra_metadata.get("parser_warnings", []))
    if document.extra_metadata.get("title_inferred"):
        flags.append("title_inferred")
    for key in ("ingredients", "instructions"):
        if not sections[key]:
            flags.append(f"missing_{key}")
    if text.casefold().count("калорийность") > 1:
        flags.append("ambiguous_nutrition")
    content = recipe_content(title, sections)
    origin = {
        "document_id": document.document_id, "source_id": document.source_id,
        "source": document.source, "source_type": document.source_type,
        "title": document.title, "raw_path": document.raw_path,
        "content_hash": document.content_hash, "fetched_at": document.fetched_at,
        "updated_at": document.updated_at, "extra_metadata": document.extra_metadata,
    }
    return {
        "schema_version": 1, "processing_version": PROCESSING_VERSION,
        "document_id": document.document_id, "source_id": document.source_id,
        "source": document.source, "source_type": document.source_type,
        "title": title, "content": content, "sections": sections,
        "raw_content_hash": document.content_hash, "content_hash": text_hash(content),
        "fetched_at": document.fetched_at, "updated_at": document.updated_at,
        "raw_path": document.raw_path, "extra_metadata": document.extra_metadata,
        "quality_flags": sorted(set(flags)), "sources": [origin],
    }
