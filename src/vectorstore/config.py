import re
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from src.common.paths import PROJECT_ROOT

DEFAULTS = {
    "mode": "server", "url": "http://127.0.0.1:6333", "api_key_env": "QDRANT_API_KEY",
    "timeout": 15, "collection_prefix": "lab1_recipes_bge_m3", "batch_size": 128,
    "input_dir": "data/embeddings/bge_m3", "output_dir": "data/vectorstore",
    "local_path": "data/qdrant", "default_method": "fixed_size",
    "default_parameters": {"chunk_size": 800},
}
OWNER = "lab1-recipes"
SCHEMA_VERSION = 1


class VectorStoreError(Exception):
    """Короткая причина для консоли; исходное исключение остаётся в DEBUG."""


def resolve_path(path, root=PROJECT_ROOT) -> Path:
    path = Path(path)
    return path if path.is_absolute() else root / path


def load_config(path="config/qdrant.yaml", *, root=PROJECT_ROOT, local=None) -> dict:
    with resolve_path(path, root).open(encoding="utf-8-sig") as stream:
        data = yaml.safe_load(stream) or {}
    if not isinstance(data, dict):
        raise VectorStoreError("ожидается объект настроек Qdrant")
    config = {**DEFAULTS, **data}
    if local is not None:
        config["mode"] = "local" if local else "server"
    if config["mode"] not in {"server", "local"}:
        raise VectorStoreError("mode должен быть server или local")
    if not isinstance(config["collection_prefix"], str) or not re.fullmatch(r"[a-z][a-z0-9_]{2,63}", config["collection_prefix"]):
        raise VectorStoreError("неверный collection_prefix")
    for key in ("timeout", "batch_size"):
        if type(config[key]) is not int or config[key] < 1:
            raise VectorStoreError(f"{key} должен быть положительным целым числом")
    if not isinstance(config["url"], str):
        raise VectorStoreError("неверный адрес Qdrant")
    url = urlsplit(config["url"])
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise VectorStoreError("неверный адрес Qdrant; ключ задаётся через переменную окружения")
    if not isinstance(config["api_key_env"], str) or not config["api_key_env"].isidentifier():
        raise VectorStoreError("неверное имя переменной ключа Qdrant")
    for key in ("input_dir", "output_dir", "local_path"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise VectorStoreError(f"неверный путь {key}")
        config[key] = str(resolve_path(config[key], root).resolve())
    # Локальная база — только в отдельном каталоге data/, который покрыт мастер-сбросом.
    local_path = Path(config["local_path"])
    data_root = (root / "data").resolve()
    protected = (root / "data/input_docs").resolve()
    if (local_path == data_root or not local_path.is_relative_to(data_root)
            or local_path.is_relative_to(protected) or protected.is_relative_to(local_path)):
        raise VectorStoreError("local_path должен быть отдельным каталогом внутри data, вне input_docs")
    from src.chinking.config import effective_parameters

    try:
        effective_parameters(config["default_method"], config["default_parameters"])
    except Exception as error:
        raise VectorStoreError("неверный способ или параметры тестового поиска") from error
    return config
