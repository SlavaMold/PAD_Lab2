import math
from pathlib import Path
from time import perf_counter

from src.chinking.config import effective_parameters
from src.common.documents import utc_now
from src.common.logging import get_logger, source_label
from src.common.storage import write_json_atomic
from src.embeddings.bge_encoder import BGEEncoder, validate_vectors
from src.embeddings.config import encoder_spec, fingerprint, load_config as load_embedding_config
from .client import alias_targets, models, open_client, validate_collection
from .config import VectorStoreError, load_config
from .indexer import collection_alias

logger = get_logger("vectorstore")


def run_query(query: str, config_path="config/qdrant.yaml", *, embeddings_config="config/embeddings.yaml",
              method=None, chunk_size=None, chunk_overlap=None, top_k=3, score_threshold=None,
              document_id=None, source_type=None, local=None, encoder=None, local_files_only=None) -> dict:
    started = perf_counter()
    if not isinstance(query, str) or not query.strip():
        raise VectorStoreError("вопрос не должен быть пустым")
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise VectorStoreError("top_k должен быть от 1 до 100")
    if score_threshold is not None and (not isinstance(score_threshold, (int, float))
            or isinstance(score_threshold, bool) or not math.isfinite(score_threshold) or not -1 <= score_threshold <= 1):
        raise VectorStoreError("порог Cosine должен быть от -1 до 1")
    config = load_config(config_path, local=local)
    method = method or config["default_method"]
    options = {"chunk_size": 800, "chunk_overlap": 150}
    if method == config["default_method"]:
        options.update(config["default_parameters"])
    if chunk_size is not None:
        options["chunk_size"] = chunk_size
    if chunk_overlap is not None:
        options["chunk_overlap"] = chunk_overlap
    try:
        parameters = effective_parameters(method, options)
    except Exception as error:
        raise VectorStoreError("неверные параметры chunking для поиска") from error
    alias = collection_alias(config, method, parameters)
    embedding_config = load_embedding_config(embeddings_config, local_files_only=local_files_only)
    model_fingerprint = fingerprint(encoder_spec(embedding_config))
    logger.info("Запрос | %s | Top-K: %d", method, top_k)
    with open_client(config) as client:
        target = alias_targets(client).get(alias)
        if target is None:
            raise VectorStoreError("коллекция не найдена; сначала запустите индексацию выбранного набора")
        metadata = validate_collection(client, target, config)
        if metadata.get("method") != method or metadata.get("parameters") != parameters:
            raise VectorStoreError("alias указывает на другой вариант chunking; повторите индексацию")
        if (metadata.get("model_fingerprint") != model_fingerprint
                or fingerprint(metadata["model"]) != model_fingerprint):
            raise VectorStoreError("модель вопроса не совпадает с моделью базы; повторите embeddings и индексацию")
        encoder = encoder if encoder is not None else BGEEncoder(embedding_config)
        vector = encoder.encode_query(query.strip())
        vector = validate_vectors([vector], 1, embedding_config["dimension"], embedding_config["normalize_embeddings"])[0]
        api = models()
        conditions = []
        for key, value in (("document_id", document_id), ("source_type", source_type)):
            if value is not None:
                conditions.append(api.FieldCondition(key=key, match=api.MatchValue(value=value)))
        search_started = perf_counter()
        response = client.query_points(
            collection_name=target, query=vector.tolist(), limit=top_k,
            with_payload=True, with_vectors=False, score_threshold=score_threshold,
            query_filter=api.Filter(must=conditions) if conditions else None,
        )
        search_seconds = perf_counter() - search_started
        hits = []
        for hit in response.points:
            payload = hit.payload or {}
            if payload.get("model_fingerprint") != model_fingerprint or not isinstance(payload.get("content"), str):
                raise VectorStoreError("результат Qdrant содержит несовместимые метаданные")
            hits.append({"id": str(hit.id), "score": float(hit.score), "payload": payload})
    report = {
        "schema_version": 1, "generated_at": utc_now(), "query": query.strip(),
        "alias": alias, "collection": target, "mode": config["mode"],
        "model_fingerprint": model_fingerprint, "method": method, "parameters": parameters,
        "top_k": top_k, "score_threshold": score_threshold,
        "filters": {"document_id": document_id, "source_type": source_type},
        "search_seconds": search_seconds, "total_seconds": perf_counter() - started,
        "count": len(hits), "hits": hits, "errors": 0,
    }
    path = Path(config["output_dir"]) / "query_result.json"
    write_json_atomic(path, report)
    logger.info("Поиск | найдено: %d | Qdrant: %.3f с | всего: %.1f с | ошибок: 0",
                len(hits), search_seconds, report["total_seconds"])
    for rank, hit in enumerate(hits[:3], 1):
        payload = hit["payload"]
        title = " ".join(str(payload.get("title") or "Без названия").split())[:55]
        source = str(payload.get("source") or payload.get("raw_path") or "источник не указан")
        logger.info("%d. %s | score: %.4f | %s", rank, title, hit["score"], source_label(source))
        preview = " ".join(payload["content"].split())
        logger.info("Текст | %s%s", preview[:140], "…" if len(preview) > 140 else "")
    if not hits:
        logger.info("Подходящих фрагментов нет")
    logger.info("Ответ | query_result.json | полные тексты и источники | результатов: %d", len(hits))
    return report
