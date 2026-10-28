import argparse

import yaml

from src.common.logging import get_logger, log_error, source_label
from src.common.paths import project_path
from .registry import Registry

logger = get_logger("grabber")


def load_sources(config_path="config/sources.yaml") -> dict:
    with project_path(config_path).open(encoding="utf-8-sig") as stream:
        data = yaml.safe_load(stream) or {}
    if not isinstance(data, dict):
        raise ValueError("Конфигурация источников должна быть объектом")
    for key in ("web_sources", "doc_sources", "docx_sources"):
        values = data.get(key) or []
        if not isinstance(values, list) or not all(isinstance(item, str) and item.strip() for item in values):
            raise ValueError(f"Некорректный список {key}")
        data[key] = list(dict.fromkeys(values))
    return data


def run(config_path="config/sources.yaml", registry_path="registry.json", local_only=False) -> dict:
    # Ленивые импорты: очистка готового корпуса не требует сетевых парсеров.
    from .doc_grabber import grab_doc_source
    from .docx_grabber import grab_docx_source
    from .web_grabber import grab_web_source

    sources = load_sources(config_path)
    registry = Registry(registry_path)
    jobs = []
    for key, handler in (("web_sources", grab_web_source), ("doc_sources", grab_doc_source), ("docx_sources", grab_docx_source)):
        if local_only and key == "web_sources":
            continue
        jobs.extend((source, handler) for source in sources[key])
    stats = dict(sources=len(jobs), loaded=0, changed=0, unchanged=0, removed=0, warnings=0, errors=0)
    logger.info("Старт | источников: %d%s", len(jobs), " | только локальные" if local_only else "")
    for source, handler in jobs:
        label = source_label(source)
        try:
            result = handler(source, registry)
            registry.save()
        except Exception as error:
            stats["errors"] += 1
            log_error(logger, label, error)
            # Уже сохранённые документы не теряются при сбое следующего рецепта.
            # prune_source вызывается только после успешного разбора всего источника.
            registry.save()
            continue
        stats["loaded"] += result.total
        stats["changed"] += len(result.documents)
        stats["unchanged"] += result.unchanged
        stats["removed"] += result.removed
        stats["warnings"] += result.warnings
        message = "%s | документов: %d | новых/обновлено: %d | без изменений: %d"
        if result.removed:
            message += f" | убрано из реестра: {result.removed}"
        if result.warnings:
            message += f" | проверить: {result.warnings}"
        logger.info(message, label, result.total, len(result.documents), result.unchanged)
    logger.info(
        "Готово | загружено: %d | новых/обновлено: %d | без изменений: %d | проверить: %d | ошибок: %d",
        stats["loaded"], stats["changed"], stats["unchanged"], stats["warnings"], stats["errors"],
    )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Сбор рецептов из Web, DOC и DOCX")
    parser.add_argument("--config", default="config/sources.yaml")
    parser.add_argument("--registry", default="registry.json")
    parser.add_argument("--local-only", action="store_true", help="Не скачивать веб-страницы")
    args = parser.parse_args()
    try:
        return int(run(args.config, args.registry, args.local_only)["errors"] > 0)
    except Exception as error:
        log_error(logger, "Запуск", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
