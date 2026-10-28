import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.chinking.config import METHOD_CHOICES, STRATEGIES, effective_parameters, variant_name
from src.common.documents import text_hash, utc_now
from src.common.logging import brief_error, get_logger, log_error
from src.common.paths import portable_path, project_path
from src.common.storage import write_json_atomic
from src.embeddings.bge_encoder import BGEEncoder, validate_vectors
from src.embeddings.cache import VectorCache
from src.embeddings.config import EmbeddingError, encoder_spec, fingerprint, load_config
from src.embeddings.storage import load_embeddings, save_embeddings

logger = get_logger("embeddings")


def read_chunks(path: Path) -> dict:
    if not path.is_file():
        raise EmbeddingError("файл чанков не найден; сначала запустите chunking")
    serialized = path.read_text(encoding="utf-8-sig")
    chunks, seen = [], set()
    method, parameters = None, None
    for line_number, line in enumerate(serialized.splitlines(), 1):
        if not line.strip():
            continue
        try:
            chunk = json.loads(line)
            if not isinstance(chunk, dict):
                raise ValueError("ожидается JSON-объект")
            for key in ("chunk_id", "document_id", "content", "embedding_text"):
                if not isinstance(chunk.get(key), str) or not chunk[key].strip():
                    raise ValueError(f"нет поля {key}")
            if chunk.get("schema_version", 1) != 1 or chunk["chunk_id"] in seen:
                raise ValueError("неверная версия или повторяющийся chunk_id")
            if chunk.get("content_hash") != text_hash(chunk["content"]):
                raise ValueError("хеш чанка не соответствует тексту")
            current_method, current_parameters = chunk["method"], chunk["parameters"]
            if current_method not in STRATEGIES or not isinstance(current_parameters, dict):
                raise ValueError("неизвестная стратегия")
            expected = effective_parameters(current_method, current_parameters)
            if expected != current_parameters:
                raise ValueError("неверные параметры chunking")
            if method is not None and (method != current_method or parameters != current_parameters):
                raise ValueError("в одном файле смешаны стратегии или параметры")
            method, parameters = current_method, current_parameters
            seen.add(chunk["chunk_id"])
            chunks.append(chunk)
        except Exception as error:
            logger.debug("Неверный чанк: %s, строка %d", path, line_number, exc_info=True)
            raise EmbeddingError(f"чанки: неверные данные в строке {line_number}") from error
    if not chunks:
        raise EmbeddingError("файл чанков пуст")
    return {"path": path, "chunks": chunks, "method": method, "parameters": parameters, "input_hash": text_hash(serialized)}


def discover_inputs(config: dict, method="all", input_paths=None) -> list[Path]:
    if input_paths is not None:
        paths = list(dict.fromkeys(project_path(path).resolve() for path in input_paths))
    else:
        if method not in METHOD_CHOICES:
            raise EmbeddingError("неизвестный способ chunking")
        root = project_path(config["input_dir"])
        paths = sorted(root.glob("*/*/chunks.jsonl"))
        if method != "all":
            paths = [path for path in paths if path.parent.parent.name == method]
    if not paths:
        raise EmbeddingError("наборы чанков не найдены; сначала запустите chunking")
    return paths


def encode_dataset(dataset: dict, encoder, cache: VectorCache, config: dict) -> tuple[np.ndarray, dict]:
    chunks = dataset["chunks"]
    texts = {text_hash(chunk["embedding_text"]): chunk["embedding_text"] for chunk in chunks}
    values = {key: cache.get(text) for key, text in texts.items()}
    pending = [key for key, value in values.items() if value is None]
    cached_rows = sum(values[text_hash(chunk["embedding_text"])] is not None for chunk in chunks)
    corrupt_before_encode = cache.corrupt
    if corrupt_before_encode:
        logger.warning("Кеш | повреждённых элементов: %d | пересчёт", corrupt_before_encode)
        cache.corrupt = 0
    last_progress = perf_counter()
    for start in range(0, len(pending), config["batch_size"]):
        keys = pending[start:start + config["batch_size"]]
        batch = encoder.encode_texts([texts[key] for key in keys])
        batch = validate_vectors(batch, len(keys), config["dimension"], config["normalize_embeddings"])
        for key, vector in zip(keys, batch):
            cache.put(texts[key], vector)
            values[key] = vector
        if perf_counter() - last_progress >= 30:
            logger.info("BGE-M3 | текстов готово: %d/%d", min(start + len(keys), len(pending)), len(pending))
            last_progress = perf_counter()
    vectors = np.stack([values[text_hash(chunk["embedding_text"])] for chunk in chunks])
    validate_vectors(vectors, len(chunks), config["dimension"], config["normalize_embeddings"])
    return vectors, {
        "vectors": len(chunks), "cached": cached_rows, "new": len(chunks) - cached_rows,
        "encoded_texts": len(pending), "repaired_cache": corrupt_before_encode,
    }


def run(method="all", config_path="config/embeddings.yaml", *, input_paths=None,
        device=None, batch_size=None, local_files_only=None, encoder=None) -> dict:
    config = load_config(config_path, device=device, batch_size=batch_size, local_files_only=local_files_only)
    paths = discover_inputs(config, method, input_paths)
    datasets = [read_chunks(path) for path in paths]
    variants = [(item["method"], variant_name(item["parameters"])) for item in datasets]
    if len(set(variants)) != len(variants):
        raise EmbeddingError("несколько наборов одной конфигурации; запускайте их отдельно")
    spec = encoder_spec(config)
    model_fingerprint = fingerprint(spec)
    encoder = encoder if encoder is not None else BGEEncoder(config)
    cache = VectorCache(project_path(config["cache_dir"]), model_fingerprint, config)
    root = project_path(config["output_dir"]) / "bge_m3"
    totals = Counter(files=len(datasets), vectors=0, new=0, cached=0, encoded_texts=0, errors=0)
    results = []
    logger.info("Старт | BGE-M3 | наборов: %d | чанков: %d", len(datasets), sum(len(d["chunks"]) for d in datasets))
    for dataset in datasets:
        label = f"{dataset['method']}/{variant_name(dataset['parameters'])}"
        folder = root / dataset["method"] / variant_name(dataset["parameters"])
        try:
            previous = None
            if (folder / "manifest.json").exists():
                try:
                    _, _, previous = load_embeddings(folder)
                except Exception:
                    logger.warning("%s | повреждённый набор | восстановление", label)
                    logger.debug("Повреждённый набор: %s", folder, exc_info=True)
            if previous and previous["input_hash"] == dataset["input_hash"] and previous["model_fingerprint"] == model_fingerprint:
                stats = {"vectors": len(dataset["chunks"]), "cached": len(dataset["chunks"]), "new": 0, "encoded_texts": 0, "repaired_cache": 0}
                unchanged = True
            else:
                vectors, stats = encode_dataset(dataset, encoder, cache, config)
                manifest = {
                    "model": spec, "model_fingerprint": model_fingerprint,
                    "input_path": portable_path(dataset["path"]), "input_hash": dataset["input_hash"],
                    "chunking_method": dataset["method"], "chunking_parameters": dataset["parameters"],
                    "runtime": {"device": getattr(encoder, "device", None) or "cache", "batch_size": config["batch_size"]},
                }
                save_embeddings(folder, vectors, dataset["chunks"], manifest)
                unchanged = False
            result = {"method": dataset["method"], "parameters": dataset["parameters"],
                      "path": portable_path(folder), "input_hash": dataset["input_hash"], "unchanged": unchanged, **stats}
            for key in ("vectors", "cached", "new", "encoded_texts"):
                totals[key] += stats[key]
            logger.info("%s | векторов: %d | новых: %d | кеш: %d%s", label, stats["vectors"], stats["new"], stats["cached"], " | без изменений" if unchanged else "")
            results.append(result)
        except Exception as error:
            totals["errors"] += 1
            log_error(logger, label, error)
            results.append({"method": dataset["method"], "path": portable_path(folder), "error": brief_error(error)})
    report = {"generated_at": utc_now(), "model": spec, "model_fingerprint": model_fingerprint,
              "stats": dict(totals), "results": results}
    write_json_atomic(root / "run_report.json", report)
    logger.info("Готово | векторов: %d | новых: %d | кеш: %d | ошибок: %d", totals["vectors"], totals["new"], totals["cached"], totals["errors"])
    logger.info("Результаты | %s", portable_path(root))
    return {**dict(totals), "results": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Векторизация чанков через BGE-M3")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--method", choices=METHOD_CHOICES, default="all")
    selection.add_argument("--input", dest="input_paths", action="append", help="Путь к chunks.jsonl (можно повторять)")
    parser.add_argument("--config", dest="config_path", default="config/embeddings.yaml")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--local-files-only", action="store_true", default=None)
    args = parser.parse_args()
    try:
        return int(run(**vars(args))["errors"] > 0)
    except KeyboardInterrupt:
        logger.info("Векторизация отменена")
        return 130
    except Exception as error:
        log_error(logger, "Векторизация", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
