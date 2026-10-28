import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.documents import text_hash, utc_now
from src.common.logging import get_logger, log_error
from src.common.paths import portable_path, project_path
from src.common.storage import write_json_atomic, write_text_atomic
from src.chinking.config import (
    CHUNKING_VERSION, METHOD_CHOICES, STRATEGIES, ChunkingError,
    effective_parameters, load_config, variant_name,
)
from src.chinking.processor import chunk_document, validate_document

logger = get_logger("chunking")


def choose_method() -> str | None:
    print("\nВыберите способ разбиения:")
    for index, (label, _) in enumerate(STRATEGIES.values(), 1):
        print(f"  {index}. {label}")
    print("  5. Все четыре способа\n  0. Пропустить разбиение")
    options = {str(index): method for index, method in enumerate(STRATEGIES, 1)}
    options["5"] = "all"
    while True:
        try:
            answer = input("Ваш выбор [0–5]: ").strip()
        except EOFError as error:
            raise ChunkingError("нет выбора; укажите --method или --chunking-method") from error
        if answer == "0":
            return None
        if answer in options:
            return options[answer]
        print("Введите число от 0 до 5.")


def read_documents(path: Path) -> tuple[list[dict], str]:
    if not path.exists():
        raise ChunkingError("корпус не найден; сначала запустите preprocessing")
    serialized = path.read_text(encoding="utf-8-sig")
    documents = []
    seen = set()
    for number, line in enumerate(serialized.splitlines(), 1):
        if not line.strip():
            continue
        try:
            document = json.loads(line)
            validate_document(document)
            if document["document_id"] in seen:
                raise ChunkingError("повторяется ID документа")
        except (ValueError, ChunkingError) as error:
            reason = str(error) if isinstance(error, ChunkingError) else "неверный JSON"
            raise ChunkingError(f"строка {number}: {reason}") from error
        seen.add(document["document_id"])
        documents.append(document)
    if not documents:
        raise ChunkingError("корпус пуст; сначала запустите preprocessing")
    return documents, text_hash(serialized)


def run(method=None, config_path="config/chunking.yaml", *, input_path=None,
        output_dir=None, chunk_size=None, chunk_overlap=None) -> dict:
    config = load_config(config_path)
    for key, value in (("input_path", input_path), ("output_dir", output_dir),
                       ("chunk_size", chunk_size), ("chunk_overlap", chunk_overlap)):
        if value is not None:
            config[key] = value
    if method is None:
        method = choose_method()
    if method is None:
        logger.info("Разбиение пропущено")
        return {"errors": 0, "methods": 0, "chunks": 0, "results": []}
    if method not in METHOD_CHOICES:
        raise ChunkingError("неизвестный способ разбиения")
    methods = list(STRATEGIES) if method == "all" else [method]
    # Проверяем все параметры заранее: ошибка не оставит половину эксперимента.
    parameters_by_method = {name: effective_parameters(name, config) for name in methods}
    source_path = project_path(config["input_path"])
    documents, corpus_hash = read_documents(source_path)
    destination = project_path(config["output_dir"])
    logger.info("%s | рецептов: %d | способов: %d", source_path.name, len(documents), len(methods))
    results = []
    for name in methods:
        parameters = parameters_by_method[name]
        chunks = []
        document_counts = []
        for document in documents:
            current = chunk_document(document, name, parameters)
            chunks.extend(current)
            document_counts.append({"document_id": document["document_id"], "chunks": len(current)})
        folder = destination / name / variant_name(parameters)
        chunks_path = folder / "chunks.jsonl"
        serialized = "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks)
        unchanged = chunks_path.exists() and chunks_path.read_text(encoding="utf-8") == serialized
        if not unchanged:
            write_text_atomic(chunks_path, serialized)
        lengths = [chunk["char_count"] for chunk in chunks]
        stats = {
            "documents": len(documents), "chunks": len(chunks), "errors": 0,
            "min_chars": min(lengths, default=0), "max_chars": max(lengths, default=0),
            "mean_chars": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        }
        report = {
            "schema_version": 1, "chunking_version": CHUNKING_VERSION,
            "generated_at": utc_now(), "method": name, "parameters": parameters,
            "size_unit": "characters", "input_path": portable_path(source_path),
            "input_hash": corpus_hash,
            "dataset_id": text_hash(json.dumps([corpus_hash, CHUNKING_VERSION, name, parameters], sort_keys=True))[:32],
            "stats": stats, "documents": document_counts,
        }
        write_json_atomic(folder / "report.json", report)
        logger.info("%s | чанков: %d | длина: %d–%d%s", STRATEGIES[name][0], len(chunks),
                    stats["min_chars"], stats["max_chars"], " | без изменений" if unchanged else "")
        results.append({"method": name, "path": portable_path(chunks_path), "parameters": parameters, **stats})
    logger.info("Готово | способов: %d | чанков: %d | ошибок: 0", len(results), sum(item["chunks"] for item in results))
    logger.info("Результаты | %s", portable_path(destination))
    return {"errors": 0, "methods": len(results), "chunks": sum(item["chunks"] for item in results), "results": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Разбиение рецептов на чанки: выбор способа или все варианты")
    parser.add_argument("--method", choices=METHOD_CHOICES)
    parser.add_argument("--config", dest="config_path", default="config/chunking.yaml")
    parser.add_argument("--input", dest="input_path")
    parser.add_argument("--output-dir")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    args = parser.parse_args()
    try:
        return int(run(**vars(args))["errors"] > 0)
    except KeyboardInterrupt:
        logger.info("Разбиение отменено")
        return 130
    except Exception as error:
        log_error(logger, "Разбиение", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
