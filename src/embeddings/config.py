import importlib.metadata
import json
import re

import yaml

from src.common.documents import text_hash
from src.common.paths import project_path

ENCODER_VERSION = 1
DEFAULT_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DEFAULTS = {
    "model_name": "BAAI/bge-m3", "revision": DEFAULT_REVISION, "dimension": 1024,
    "device": "cpu", "cpu_threads": 4, "batch_size": 8,
    "normalize_embeddings": True, "max_seq_length": 8192, "local_files_only": False,
    "model_cache_dir": "models/huggingface", "input_dir": "data/chunked",
    "output_dir": "data/embeddings", "cache_dir": "data/embeddings/.cache",
}


class EmbeddingError(Exception):
    """Короткое сообщение для консоли, подробности — в DEBUG-логе."""


def load_config(path="config/embeddings.yaml", **overrides) -> dict:
    with project_path(path).open(encoding="utf-8-sig") as stream:
        data = yaml.safe_load(stream) or {}
    if not isinstance(data, dict):
        raise EmbeddingError("ожидается объект настроек embeddings")
    config = {**DEFAULTS, **data, **{key: value for key, value in overrides.items() if value is not None}}
    if config["model_name"] != "BAAI/bge-m3" or config["dimension"] != 1024:
        raise EmbeddingError("этот encoder рассчитан на BAAI/bge-m3, размерность 1024")
    if not isinstance(config["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", config["revision"]):
        raise EmbeddingError("revision должен быть полным commit SHA модели")
    for key in ("batch_size", "cpu_threads", "max_seq_length"):
        if type(config[key]) is not int or config[key] < 1:
            raise EmbeddingError(f"{key} должен быть положительным целым числом")
    if config["max_seq_length"] > 8192:
        raise EmbeddingError("BGE-M3 поддерживает максимум 8192 токена")
    if config["device"] not in {"cpu", "cuda", "auto"}:
        raise EmbeddingError("device должен быть cpu, cuda или auto")
    for key in ("normalize_embeddings", "local_files_only"):
        if type(config[key]) is not bool:
            raise EmbeddingError(f"{key} должен быть true или false")
    for key in ("model_cache_dir", "input_dir", "output_dir", "cache_dir"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise EmbeddingError(f"неверный путь {key}")
    return config


def encoder_spec(config: dict) -> dict:
    try:
        libraries = {name: importlib.metadata.version(name) for name in (
            "sentence-transformers", "transformers", "torch", "tokenizers", "numpy",
        )}
    except importlib.metadata.PackageNotFoundError as error:
        raise EmbeddingError("установите зависимости из requirements-embeddings.txt") from error
    return {
        "encoder_version": ENCODER_VERSION, "backend": "sentence_transformers",
        "model_name": config["model_name"], "revision": config["revision"],
        "dimension": config["dimension"], "normalize_embeddings": config["normalize_embeddings"],
        "max_seq_length": config["max_seq_length"], "precision": "float32",
        "query_prompt": "", "document_prompt": "", "libraries": libraries,
    }


def fingerprint(spec: dict) -> str:
    return text_hash(json.dumps(spec, sort_keys=True, ensure_ascii=False))
