import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from src.common.documents import utc_now
from src.common.logging import brief_error, get_logger, log_error, source_label
from src.common.paths import portable_path, project_path
from src.common.storage import write_json_atomic, write_text_atomic
from src.grabber.registry import Registry
from .processor import PROCESSING_VERSION, TooShortDocument, preprocess_document

logger = get_logger("preprocessing")


def load_config(config_path="config/preprocessing.yaml") -> dict:
    with project_path(config_path).open(encoding="utf-8-sig") as stream:
        data = yaml.safe_load(stream) or {}
    if not isinstance(data, dict):
        raise ValueError("Некорректная конфигурация preprocessing")
    config = {"min_content_chars": 50, "deduplicate": True, "output_dir": "data/processed", **data}
    if type(config["min_content_chars"]) is not int or config["min_content_chars"] < 1:
        raise ValueError("min_content_chars должен быть положительным целым числом")
    if type(config["deduplicate"]) is not bool or not isinstance(config["output_dir"], str) or not config["output_dir"]:
        raise ValueError("Неверные параметры preprocessing")
    return config


def read_previous(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return {item["document_id"]: item for item in (
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        )}
    except (ValueError, KeyError, TypeError):
        logger.warning("Предыдущий корпус повреждён | будет пересобран")
        return {}


def run(registry_path="registry.json", config_path="config/preprocessing.yaml", output_dir=None) -> dict:
    config = load_config(config_path)
    registry = Registry(registry_path)
    if not registry.data:
        raise ValueError("Реестр пуст: сначала запустите сбор")
    destination = project_path(output_dir or config["output_dir"])
    corpus_path = destination / "documents.jsonl"
    previous = read_previous(corpus_path)
    stats = dict(loaded=0, saved=0, changed=0, unchanged=0, removed=0,
                 duplicates=0, rejected=0, warnings=0, errors=0, migrated=0)
    per_source = defaultdict(Counter)
    quality_counts = Counter()
    issues = []
    review = []
    source_errors = defaultdict(set)
    corpus = []
    seen = {}
    logger.info("Старт | документов в реестре: %d", len(registry.data))
    for source_id in sorted(registry.data):
        source = registry.data[source_id].get("source", source_id.split("::", 1)[0])
        counts = per_source[source]
        counts["loaded"] += 1
        stats["loaded"] += 1
        try:
            document = registry.load_document(source_id)
            if not registry.data[source_id].get("document_path"):
                registry.migrate_document(document)
                stats["migrated"] += 1
            processed = preprocess_document(document, config["min_content_chars"])
        except TooShortDocument:
            stats["rejected"] += 1
            counts["rejected"] += 1
            issues.append({"source_id": source_id, "reason": "too_short"})
            continue
        except Exception as error:
            stats["errors"] += 1
            counts["errors"] += 1
            issues.append({"source_id": source_id, "reason": type(error).__name__})
            source_errors[source].add(brief_error(error))
            logger.debug("Ошибка документа: %s", source_id, exc_info=True)
            continue
        if processed["quality_flags"]:
            stats["warnings"] += 1
            counts["warnings"] += 1
            quality_counts.update(processed["quality_flags"])
            review.append({
                "document_id": document.document_id, "title": processed["title"],
                "source": document.source, "quality_flags": processed["quality_flags"],
            })
        fingerprint = processed["content_hash"]
        if config["deduplicate"] and fingerprint in seen:
            canonical = seen[fingerprint]
            canonical["sources"].extend(processed["sources"])
            canonical["quality_flags"] = sorted(set(canonical["quality_flags"] + processed["quality_flags"]))
            stats["duplicates"] += 1
            counts["duplicates"] += 1
        else:
            corpus.append(processed)
            seen[fingerprint] = processed
            counts["saved"] += 1
    registry.save()
    for source, counts in per_source.items():
        message = "%s | прочитано: %d | в корпус: %d"
        if counts["warnings"]:
            message += f" | проверить: {counts['warnings']}"
        if counts["duplicates"]:
            message += f" | дублей: {counts['duplicates']}"
        if counts["rejected"]:
            message += f" | коротких: {counts['rejected']}"
        if counts["errors"]:
            message += f" | ошибок: {counts['errors']} ({'; '.join(sorted(source_errors[source]))})"
        log = logger.error if counts["errors"] else logger.warning if counts["warnings"] or counts["rejected"] else logger.info
        log(message, source_label(source), counts["loaded"], counts["saved"])
    current_ids = {item["document_id"] for item in corpus}
    stats["saved"] = len(corpus)
    stats["changed"] = sum(previous.get(item["document_id"]) != item for item in corpus)
    stats["unchanged"] = stats["saved"] - stats["changed"]
    stats["removed"] = len(set(previous) - current_ids)
    # Пустой результат при ошибках не затирает ранее собранный рабочий корпус.
    published = bool(corpus) or stats["errors"] == 0
    if published:
        serialized = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in corpus)
        if not corpus_path.exists() or corpus_path.read_text(encoding="utf-8") != serialized:
            write_text_atomic(corpus_path, serialized)
    report = {
        "generated_at": utc_now(), "processing_version": PROCESSING_VERSION,
        "config": config, "stats": stats, "published": published,
        "quality_flags": dict(quality_counts), "review": review, "issues": issues,
    }
    write_json_atomic(destination / "report.json", report)
    logger.info(
        "Готово | сохранено: %d | без изменений: %d | дублей: %d | отклонено: %d | ошибок: %d",
        stats["saved"], stats["unchanged"], stats["duplicates"], stats["rejected"], stats["errors"],
    )
    if published:
        logger.info("Результат | %s", portable_path(corpus_path))
    else:
        logger.warning("Корпус не обновлён | нет пригодных документов")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Очистка рецептов и сохранение JSONL-корпуса")
    parser.add_argument("--registry", default="registry.json")
    parser.add_argument("--config", default="config/preprocessing.yaml")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    try:
        return int(run(args.registry, args.config, args.output_dir)["errors"] > 0)
    except Exception as error:
        log_error(logger, "Запуск", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
