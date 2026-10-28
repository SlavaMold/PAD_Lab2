import copy
import re

from .config import RetrievalError


def filter_candidates(hits: list[dict], config: dict) -> tuple[list[dict], dict]:
    """Фильтры до reranker. Разные рецепты с одинаковыми фразами не склеиваются."""
    counts = {key: 0 for key in ("similarity", "short", "duplicate", "metadata")}
    result, seen_ids, seen_texts = [], set(), set()
    # Первый сохраняемый дубль должен иметь лучший dense score.
    for hit in sorted(hits, key=lambda x: (-x["score"], x.get("retrieval_rank", 0))):
        payload = hit["payload"]
        if ((config["source_types"] and payload.get("source_type") not in config["source_types"])
                or (config["document_ids"] and payload.get("document_id") not in config["document_ids"])):
            counts["metadata"] += 1
            continue
        if config["similarity_threshold"] is not None and hit["score"] < config["similarity_threshold"]:
            counts["similarity"] += 1
            continue
        text = re.sub(r"\s+", " ", payload["content"]).strip()
        if len(text) < config["min_content_chars"]:
            counts["short"] += 1
            continue
        key = (payload["document_id"], text.casefold())
        if config["deduplicate"] and (hit["id"] in seen_ids or key in seen_texts):
            counts["duplicate"] += 1
            # Сохраняем происхождение точных дублей в метаданных оставленного фрагмента.
            for retained in result:
                p = retained["payload"]
                if retained["id"] == hit["id"] or (p["document_id"], re.sub(r"\s+", " ", p["content"]).strip().casefold()) == key:
                    p.setdefault("duplicate_chunk_ids", []).append(payload["chunk_id"])
                    sources = p.setdefault("sources", [])
                    for source in payload.get("sources", []):
                        if source not in sources:
                            sources.append(copy.deepcopy(source))
                    break
            continue
        result.append(copy.deepcopy(hit))
        seen_ids.add(hit["id"])
        seen_texts.add(key)
    return result, counts


def context_block(hit: dict, rank: int) -> str:
    p = hit["payload"]
    source = p.get("source") or p.get("raw_path") or "источник не указан"
    return f"[{rank}] {p.get('title') or 'Без названия'}\nИсточник: {source}\n{p['content']}"


def select_context(hits: list[dict], config: dict) -> tuple[list[dict], str, dict]:
    counts = {key: 0 for key in ("rerank_threshold", "document_limit", "per_document", "context_k", "budget")}
    result, documents, blocks = [], {}, []
    for hit in hits:
        if config["rerank"]:
            if "rerank_score" not in hit:
                raise RetrievalError("нет оценки reranker для кандидата")
            if config["rerank_threshold"] is not None and hit["rerank_score"] < config["rerank_threshold"]:
                counts["rerank_threshold"] += 1
                continue
        document = hit["payload"]["document_id"]
        if len(result) >= config["context_k"]:
            counts["context_k"] += 1
            continue
        if document not in documents and len(documents) >= config["max_documents"]:
            counts["document_limit"] += 1
            continue
        if documents.get(document, 0) >= config["max_chunks_per_document"]:
            counts["per_document"] += 1
            continue
        block = context_block(hit, len(result) + 1)
        if len("\n\n".join([*blocks, block])) > config["max_context_chars"]:
            counts["budget"] += 1
            continue
        result.append(copy.deepcopy(hit))
        blocks.append(block)
        documents[document] = documents.get(document, 0) + 1
    return result, "\n\n".join(blocks), counts
