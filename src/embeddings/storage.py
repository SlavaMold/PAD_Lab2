import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path

import numpy as np

from src.common.documents import text_hash, utc_now
from src.common.storage import write_json_atomic, write_text_atomic
from .bge_encoder import validate_vectors
from .config import EmbeddingError


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_array_atomic(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            np.save(stream, array, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_embeddings(folder: str | Path) -> tuple[np.ndarray, list[dict], dict]:
    """Проверяет согласованность матрицы и её строк перед будущей индексацией."""
    folder = Path(folder).resolve()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise EmbeddingError("неподдерживаемая версия manifest embeddings")
    paths = {}
    for name in ("vectors", "chunks"):
        path = (folder / manifest["artifacts"][name]["path"]).resolve()
        if not path.is_relative_to(folder) or file_hash(path) != manifest["artifacts"][name]["sha256"]:
            raise EmbeddingError("файлы embeddings не соответствуют manifest")
        paths[name] = path
    vectors = np.load(paths["vectors"], allow_pickle=False)
    if vectors.dtype != np.float32:
        raise EmbeddingError("матрица embeddings должна иметь dtype float32")
    chunks = [json.loads(line) for line in paths["chunks"].read_text(encoding="utf-8").splitlines() if line.strip()]
    validate_vectors(vectors, manifest["count"], manifest["model"]["dimension"], manifest["model"]["normalize_embeddings"])
    if len(chunks) != manifest["count"] or len({chunk["chunk_id"] for chunk in chunks}) != len(chunks):
        raise EmbeddingError("нарушено соответствие строк и чанков")
    for index, chunk in enumerate(chunks):
        if chunk["embedding_row"] != index or chunk["embedding_text_hash"] != text_hash(chunk["embedding_text"]):
            raise EmbeddingError("нарушено соответствие строк и чанков")
    return vectors, chunks, manifest


def save_embeddings(folder: Path, vectors: np.ndarray, chunks: list[dict], manifest: dict) -> dict:
    """Готовит снимок целиком, затем атомарно переключает manifest на него."""
    snapshots = folder / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=snapshots, prefix=".build-"))
    try:
        write_array_atomic(staging / "vectors.npy", vectors)
        rows = [{**chunk, "embedding_row": index, "embedding_text_hash": text_hash(chunk["embedding_text"])}
                for index, chunk in enumerate(chunks)]
        write_text_atomic(staging / "chunks.jsonl", "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in rows))
        checksums = {"vectors": file_hash(staging / "vectors.npy"), "chunks": file_hash(staging / "chunks.jsonl")}
        snapshot_id = text_hash(json.dumps([manifest["model_fingerprint"], manifest["input_hash"], checksums], sort_keys=True))[:24]
        target = snapshots / snapshot_id
        # Не заменяем содержимое существующих снимков: при восстановлении создаётся новый.
        if target.exists():
            target = snapshots / f"{snapshot_id}-{uuid.uuid4().hex[:8]}"
        filenames = {"vectors": "vectors.npy", "chunks": "chunks.jsonl"}
        complete = {
            **manifest, "schema_version": 1, "generated_at": utc_now(), "count": len(chunks),
            "artifacts": {
                name: {"path": f"snapshots/{target.name}/{filenames[name]}", "sha256": digest}
                for name, digest in checksums.items()
            },
        }
        write_json_atomic(staging / "manifest.json", complete)
        os.replace(staging, target)
        write_json_atomic(folder / "manifest.json", complete)
        return complete
    finally:
        # Удаляем только свои временные файлы, без рекурсивного удаления каталогов.
        if staging.exists():
            for name in ("vectors.npy", "chunks.jsonl", "manifest.json"):
                (staging / name).unlink(missing_ok=True)
            staging.rmdir()
