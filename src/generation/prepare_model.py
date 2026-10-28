"""Явная загрузка Qwen3.5 в запущенную Ollama и кеширование токенизатора."""
import argparse
import sys
from pathlib import Path
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.documents import utc_now
from src.common.logging import get_logger, log_error
from src.common.paths import project_path
from src.common.storage import write_json_atomic
from src.generation.client import OllamaClient
from src.generation.config import load_config
from src.generation.prompt import QwenTokenCounter

logger = get_logger("generation")


def run(config_path="config/generation.yaml", *, check_only=False):
    config = load_config(config_path, local_files_only=True if check_only else None)
    started = perf_counter()
    logger.info("Проверка модели | %s" if check_only else "Подготовка модели | %s", config["model"])
    with OllamaClient(config) as client:
        if not check_only:
            def progress(row):
                total, done = row.get("total", 0), row.get("completed", 0)
                if total:
                    logger.info("Загрузка весов | %.0f / %.0f МБ", done / 1048576, total / 1048576)
                else:
                    logger.info("Подготовка весов | ожидание Ollama")
            client.pull(progress)
        info = client.model_info()
    QwenTokenCounter(config)
    manifest = {"schema_version": 1, "prepared_at": utc_now(), "model": info,
                "tokenizer": {"model": config["tokenizer_model"], "revision": config["tokenizer_revision"]}}
    write_json_atomic(project_path(config["output_dir"]) / "model_manifest.json", manifest)
    logger.info("Модель готова | tokenizer: готов | %.1f с | ошибок: 0", perf_counter() - started)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", dest="config_path", default="config/generation.yaml")
    parser.add_argument("--check-only", action="store_true", help="Проверка модели и локального кеша без скачивания")
    try:
        run(**vars(parser.parse_args()))
        return 0
    except KeyboardInterrupt:
        logger.info("Подготовка отменена")
        return 130
    except Exception as error:
        log_error(logger, "Модель | ошибок: 1", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
