import argparse
import sys
from pathlib import Path
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.chinking.config import METHOD_CHOICES
from src.common.documents import utc_now
from src.common.logging import brief_error, get_logger, log_error
from src.common.storage import write_json_atomic
from src.vectorstore.client import database_error, open_client
from src.vectorstore.config import VectorStoreError, load_config
from src.vectorstore.indexer import discover_inputs, index_dataset, read_dataset

logger = get_logger("vectorstore")


def run(method="all", config_path="config/qdrant.yaml", *, input_paths=None, rebuild=False, local=None) -> dict:
    started = perf_counter()
    config = load_config(config_path, local=local)
    paths = discover_inputs(config, method, input_paths)
    stats = {"datasets": len(paths), "points": 0, "uploaded": 0, "unchanged": 0, "errors": 0}
    results, datasets = [], []
    logger.info("Старт | Qdrant | режим: %s | наборов: %d", config["mode"], len(paths))
    # Сначала читаем и проверяем все входы; ошибки отдельных наборов сохраняются в отчёте.
    for path in paths:
        label = f"{path.parent.name}/{path.name}"
        try:
            dataset = read_dataset(path, config)
            datasets.append(dataset)
        except Exception as error:
            stats["errors"] += 1
            log_error(logger, label, error)
            results.append({"path": str(path), "error": brief_error(error)})
    if len({item["alias"] for item in datasets}) != len(datasets):
        raise VectorStoreError("повторные наборы одной стратегии")
    if datasets:
        try:
            with open_client(config) as client:
                for dataset in datasets:
                    path = dataset["path"]
                    label = f"{path.parent.name}/{path.name}"
                    try:
                        result = index_dataset(client, dataset, config, rebuild=rebuild)
                        stats["points"] += result["count"]
                        stats["uploaded"] += result["uploaded"]
                        stats["unchanged"] += int(result["unchanged"])
                        results.append({"path": str(path), **result})
                        logger.info("%s | записей: %d | загружено: %d%s", label, result["count"], result["uploaded"],
                                    " | без изменений" if result["unchanged"] else "")
                    except Exception as error:
                        error_for_console = database_error(error)
                        stats["errors"] += 1
                        log_error(logger, label, error_for_console)
                        results.append({"path": str(path), "error": brief_error(error_for_console)})
        except Exception as error:
            stats["errors"] += 1
            log_error(logger, "Подключение Qdrant", database_error(error))
            results.append({"stage": "connection", "error": brief_error(database_error(error))})
    report = {"schema_version": 1, "generated_at": utc_now(), "mode": config["mode"],
              "collection_prefix": config["collection_prefix"], "stats": stats, "results": results}
    output = Path(config["output_dir"])
    write_json_atomic(output / "index_report.json", report)
    # Аудит текущего запуска; поиск проверяет metadata самой коллекции, а не этот файл.
    write_json_atomic(output / "index_manifest.json", {**report, "results": [r for r in results if "error" not in r]})
    logger.info("Готово | записей: %d | загружено: %d | ошибок: %d | %.1f с",
                stats["points"], stats["uploaded"], stats["errors"], perf_counter() - started)
    return {**stats, "results": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Загрузка embeddings BGE-M3 в Qdrant")
    parser.add_argument("--config", dest="config_path", default="config/qdrant.yaml")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--method", choices=METHOD_CHOICES, default="all")
    selection.add_argument("--input", dest="input_paths", action="append", help="Каталог с manifest.json embeddings")
    parser.add_argument("--rebuild", action="store_true", help="Заново загрузить даже неизменившийся набор")
    parser.add_argument("--local", action="store_true", default=None, help="Локальный Qdrant без Docker")
    args = parser.parse_args()
    try:
        return int(run(**vars(args))["errors"] > 0)
    except KeyboardInterrupt:
        logger.info("Индексация отменена")
        return 130
    except Exception as error:
        log_error(logger, "Индексация", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
