import logging
import os
from contextlib import contextmanager

from src.common.logging import get_logger
from .config import OWNER, SCHEMA_VERSION, VectorStoreError

logger = get_logger("vectorstore")


def models():
    try:
        from qdrant_client import models as api_models
    except ImportError as error:
        raise VectorStoreError("установите зависимости из requirements-vectorstore.txt") from error
    return api_models


def database_error(error: Exception) -> Exception:
    name = type(error).__name__
    if name in {"ResponseHandlingException", "ConnectError", "ConnectTimeout", "ReadTimeout"}:
        return VectorStoreError("Qdrant недоступен; проверьте запуск базы и подключение")
    if name == "UnexpectedResponse":
        code = getattr(error, "status_code", None)
        if code in {401, 403}:
            return VectorStoreError("Qdrant: нет доступа; проверьте ключ API")
        return VectorStoreError(f"Qdrant: ошибка API {code}")
    return error


@contextmanager
def open_client(config: dict):
    try:
        from qdrant_client import QdrantClient
    except ImportError as error:
        raise VectorStoreError("установите зависимости из requirements-vectorstore.txt") from error
    logging.getLogger("httpx").setLevel(logging.WARNING)
    client = None
    try:
        if config["mode"] == "local":
            client = QdrantClient(path=config["local_path"])
        else:
            client = QdrantClient(
                url=config["url"], timeout=config["timeout"],
                api_key=os.environ.get(config["api_key_env"]), check_compatibility=False,
            )
        client.get_collections()
        yield client
    except Exception as error:
        mapped = database_error(error)
        if mapped is error:
            raise
        raise mapped from error
    finally:
        if client is not None:
            client.close()


def alias_targets(client) -> dict[str, str]:
    return {item.alias_name: item.collection_name for item in client.get_aliases().aliases}


def delete_collection(client, name: str) -> bool:
    # qdrant-client 1.19.1 удаляет local collection без close SQLite.
    # На Windows это оставляет storage.sqlite открытым и мешает очистке каталога.
    # Обход изолирован здесь и покрыт тестами реального локального Qdrant.
    from qdrant_client.local.qdrant_local import QdrantLocal

    backend = getattr(client, "_client", None)
    if isinstance(backend, QdrantLocal):
        collection = backend.collections.get(name)
        if collection is not None:
            collection.close()
    return client.delete_collection(name)


def owned_metadata(info, config: dict) -> dict:
    metadata = info.config.metadata or {}
    if (metadata.get("owner") != OWNER or metadata.get("collection_prefix") != config["collection_prefix"]
            or metadata.get("schema_version") != SCHEMA_VERSION):
        raise VectorStoreError("коллекция не принадлежит этому проекту или имеет другую схему")
    return metadata


def validate_collection(client, name: str, config: dict) -> dict:
    from src.embeddings.config import fingerprint

    info = client.get_collection(name)
    metadata = owned_metadata(info, config)
    api = models()
    vector_config = info.config.params.vectors
    model = metadata.get("model")
    if (not isinstance(model, dict) or model.get("model_name") != "BAAI/bge-m3"
            or model.get("dimension") != 1024 or fingerprint(model) != metadata.get("model_fingerprint")):
        raise VectorStoreError("метаданные модели коллекции повреждены")
    if (not isinstance(vector_config, api.VectorParams)
            or vector_config.size != model["dimension"]
            or vector_config.distance != api.Distance.COSINE):
        raise VectorStoreError("размерность или метрика коллекции не соответствует embeddings")
    return metadata
