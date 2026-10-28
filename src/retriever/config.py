import math
import yaml

from src.common.paths import project_path
from src.chinking.config import effective_parameters


class RetrievalError(Exception):
    """Краткая причина ошибки поиска/фильтрации."""


DEFAULTS = {
    "method": "fixed_size", "parameters": {"chunk_size": 800},
    "candidate_k": 20, "context_k": 5, "exact_search": True, "rerank": True,
    "similarity_threshold": 0.3, "rerank_threshold": None,
    "min_content_chars": 40, "deduplicate": True, "max_documents": 4,
    "max_chunks_per_document": 2, "max_context_chars": 8000,
    "source_types": [], "document_ids": [], "output_dir": "data/retrieval",
}


def validate_config(config: dict) -> dict:
    try:
        if effective_parameters(config["method"], config["parameters"]) != config["parameters"]:
            raise ValueError()
    except Exception as error:
        raise RetrievalError("неверные параметры chunking") from error
    for key in ("candidate_k", "context_k", "max_documents", "max_chunks_per_document", "max_context_chars"):
        if type(config[key]) is not int or config[key] < 1:
            raise RetrievalError(f"{key} должен быть положительным целым числом")
    if config["candidate_k"] > 100 or config["context_k"] > config["candidate_k"]:
        raise RetrievalError("context_k ≤ candidate_k ≤ 100")
    if type(config["min_content_chars"]) is not int or config["min_content_chars"] < 0:
        raise RetrievalError("min_content_chars должен быть неотрицательным целым")
    for key in ("rerank", "exact_search", "deduplicate"):
        if type(config[key]) is not bool:
            raise RetrievalError(f"{key} должен быть bool")
    for key in ("similarity_threshold", "rerank_threshold"):
        value = config[key]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise RetrievalError(f"неверный {key}")
    if config["similarity_threshold"] is not None and not -1 <= config["similarity_threshold"] <= 1:
        raise RetrievalError("порог Cosine должен быть от -1 до 1")
    for key in ("source_types", "document_ids"):
        if not isinstance(config[key], list) or any(not isinstance(x, str) or not x for x in config[key]):
            raise RetrievalError(f"{key} должен быть списком строк")
    if set(config["source_types"]) - {"doc", "docx", "web"}:
        raise RetrievalError("неизвестный тип источника")
    if not isinstance(config["output_dir"], str) or not config["output_dir"].strip():
        raise RetrievalError("неверный output_dir")
    return config


def load_config(path="config/retrieval.yaml", **overrides) -> dict:
    with project_path(path).open(encoding="utf-8-sig") as stream:
        settings = yaml.safe_load(stream) or {}
    if not isinstance(settings, dict):
        raise RetrievalError("ожидается объект настроек retriever")
    return validate_config({**DEFAULTS, **settings, **{k: v for k, v in overrides.items() if v is not None}})
