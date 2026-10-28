import json

from src.common.documents import text_hash
from .config import CHUNKING_VERSION, STRATEGIES, ChunkingError


def validate_document(document: dict) -> None:
    if not isinstance(document, dict):
        raise ChunkingError("документ должен быть JSON-объектом")
    if document.get("schema_version", 1) != 1:
        raise ChunkingError("неподдерживаемая версия документа")
    for key in ("document_id", "title", "content", "source", "source_id"):
        if not isinstance(document.get(key), str) or not document[key].strip():
            raise ChunkingError(f"отсутствует поле {key}")
    if document.get("content_hash") != text_hash(document["content"]):
        raise ChunkingError("хеш очищенного документа не соответствует тексту")


def chunk_document(document: dict, method: str, parameters: dict) -> list[dict]:
    validate_document(document)
    _, splitter = STRATEGIES[method]
    text = document["content"]
    spans = splitter(text, title=document["title"], **parameters)
    chunks = []
    for index, span in enumerate(spans):
        content = text[span.start:span.end]
        identity = json.dumps([
            CHUNKING_VERSION, method, parameters, document["document_id"],
            document["content_hash"], span.start, span.end,
        ], sort_keys=True, ensure_ascii=False)
        chunk = {
            "schema_version": 1, "chunking_version": CHUNKING_VERSION,
            "chunk_id": text_hash(identity)[:32], "document_id": document["document_id"],
            "chunk_index": index, "chunks_in_document": len(spans),
            "method": method, "parameters": parameters,
            "title": document["title"], "section": span.section_path[-1] if span.section_path else None,
            "section_path": list(span.section_path),
            "content": content, "content_hash": text_hash(content),
            "document_content_hash": document["content_hash"],
            "start_char": span.start, "end_char": span.end, "char_count": len(content),
            "embedding_text": content if content.startswith(document["title"]) else f"{document['title']}\n\n{content}",
        }
        for key in (
            "source_id", "source", "source_type", "raw_path", "raw_content_hash",
            "fetched_at", "updated_at", "extra_metadata", "quality_flags", "sources", "processing_version",
        ):
            if key in document:
                chunk[key] = document[key]
        chunks.append(chunk)
    return chunks
