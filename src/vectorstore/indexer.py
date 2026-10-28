import json
import uuid
from pathlib import Path

from src.chinking.config import METHOD_CHOICES, effective_parameters, variant_name
from src.common.documents import text_hash, utc_now
from src.common.logging import get_logger
from src.embeddings.config import fingerprint
from src.embeddings.storage import load_embeddings
from .client import alias_targets, delete_collection, models, owned_metadata, validate_collection
from .config import OWNER, SCHEMA_VERSION, VectorStoreError

logger = get_logger("vectorstore")


def collection_alias(config: dict, method: str, parameters: dict) -> str:
    try:
        expected = effective_parameters(method, parameters)
        if expected != parameters:
            raise ValueError("неверные параметры")
    except Exception as error:
        raise VectorStoreError("неверные параметры chunking для коллекции") from error
    return f"{config['collection_prefix']}__{method}__{variant_name(parameters)}"


def discover_inputs(config: dict, method="all", input_paths=None) -> list[Path]:
    from .config import resolve_path

    if method not in METHOD_CHOICES:
        raise VectorStoreError("неизвестный способ chunking")
    if input_paths is not None:
        paths = list(dict.fromkeys(resolve_path(path).resolve() for path in input_paths))
    else:
        paths = sorted(Path(config["input_dir"]).glob("*/*/manifest.json"))
        paths = [path.parent for path in paths if method == "all" or path.parent.parent.name == method]
    if not paths:
        raise VectorStoreError("наборы embeddings не найдены; сначала запустите векторизацию")
    return paths


def read_dataset(folder: Path, config: dict) -> dict:
    vectors, chunks, manifest = load_embeddings(folder)
    if (not chunks or fingerprint(manifest["model"]) != manifest["model_fingerprint"]
            or manifest["model"].get("model_name") != "BAAI/bge-m3"
            or manifest["model"].get("dimension") != 1024):
        raise VectorStoreError("неверный manifest модели BGE-M3")
    method, parameters = manifest["chunking_method"], manifest["chunking_parameters"]
    alias = collection_alias(config, method, parameters)
    for chunk in chunks:
        if (any(not isinstance(chunk.get(key), str) or not chunk[key].strip()
                for key in ("chunk_id", "document_id", "content", "embedding_text"))
                or chunk.get("method") != method or chunk.get("parameters") != parameters
                or chunk.get("content_hash") != text_hash(chunk["content"])):
            raise VectorStoreError("метаданные чанка не соответствуют набору embeddings")
    signature = text_hash(json.dumps({
        "schema_version": SCHEMA_VERSION, "model_fingerprint": manifest["model_fingerprint"],
        "method": method, "parameters": parameters,
        "artifacts": {name: item["sha256"] for name, item in manifest["artifacts"].items()},
    }, sort_keys=True))
    return {"path": folder, "vectors": vectors, "chunks": chunks, "manifest": manifest,
            "alias": alias, "signature": signature}


def index_dataset(client, dataset: dict, config: dict, *, rebuild=False) -> dict:
    api = models()
    alias, manifest = dataset["alias"], dataset["manifest"]
    targets = alias_targets(client)
    previous = targets.get(alias)
    count = len(dataset["chunks"])
    if previous:
        metadata = validate_collection(client, previous, config)
        if (not rebuild and metadata.get("signature") == dataset["signature"]
                and metadata.get("model_fingerprint") == manifest["model_fingerprint"]
                and client.count(previous, exact=True).count == count):
            return {"alias": alias, "collection": previous, "count": count,
                    "uploaded": 0, "unchanged": True, "model_fingerprint": manifest["model_fingerprint"]}
    elif client.collection_exists(alias):
        raise VectorStoreError("имя alias уже занято коллекцией; автоматическая замена запрещена")

    physical = f"{alias}__{dataset['signature'][:16]}__{uuid.uuid4().hex[:8]}"
    metadata = {
        "owner": OWNER, "schema_version": SCHEMA_VERSION, "collection_prefix": config["collection_prefix"],
        "signature": dataset["signature"], "model": manifest["model"],
        "model_fingerprint": manifest["model_fingerprint"], "count": count,
        "method": manifest["chunking_method"], "parameters": manifest["chunking_parameters"],
        "generated_at": utc_now(),
    }
    created = False
    try:
        created = client.create_collection(
            physical, vectors_config=api.VectorParams(size=manifest["model"]["dimension"], distance=api.Distance.COSINE),
            metadata=metadata,
        )
        if not created:
            raise VectorStoreError("Qdrant не подтвердил создание коллекции")
        for start in range(0, count, config["batch_size"]):
            points = []
            for index in range(start, min(start + config["batch_size"], count)):
                chunk = dataset["chunks"][index]
                points.append(api.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{alias}/{chunk['chunk_id']}")),
                    vector=dataset["vectors"][index].tolist(),
                    payload={**chunk, "model_fingerprint": manifest["model_fingerprint"]},
                ))
            result = client.upsert(physical, points=points, wait=True)
            if result.status != api.UpdateStatus.COMPLETED:
                raise VectorStoreError("Qdrant не подтвердил запись пакета")
        if client.count(physical, exact=True).count != count:
            raise VectorStoreError("число записей Qdrant не совпало с числом чанков")
        validate_collection(client, physical, config)
        operations = []
        if previous:
            operations.append(api.DeleteAliasOperation(delete_alias=api.DeleteAlias(alias_name=alias)))
        operations.append(api.CreateAliasOperation(create_alias=api.CreateAlias(collection_name=physical, alias_name=alias)))
        if not client.update_collection_aliases(change_aliases_operations=operations):
            raise VectorStoreError("Qdrant не подтвердил переключение alias")
    except Exception:
        # При потере ответа сервер уже мог переключить alias: сначала перечитываем состояние.
        try:
            if created and physical not in alias_targets(client).values() and client.collection_exists(physical):
                owned_metadata(client.get_collection(physical), config)
                delete_collection(client, physical)
        except Exception:
            logger.debug("Не удалось убрать временную коллекцию", exc_info=True)
        raise
    if previous and previous not in alias_targets(client).values():
        owned_metadata(client.get_collection(previous), config)
        if not delete_collection(client, previous):
            raise VectorStoreError("не удалось удалить предыдущую коллекцию")
    return {"alias": alias, "collection": physical, "count": count,
            "uploaded": count, "unchanged": False, "model_fingerprint": manifest["model_fingerprint"]}
