"""Полный сброс результатов системы с сохранением data/input_docs, кода и настроек."""
import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# Запуск модулем, из IDE и командой python clear_my_system.py из src/.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.logging import get_logger, log_error
from src.common.paths import PROJECT_ROOT
from src.common.storage import write_json_atomic

logger = get_logger("purge")


@dataclass(frozen=True)
class ResetStep:
    """План без изменений на диске; reset нужен для реестров и будущих БД.

    Фабрика обработчика только проверяет состояние и возвращает план.
    reset вызывается после общей проверки, только без --dry-run, и должен
    выбрасывать исключение при ошибке. Соединения с БД закрываются в нём же.
    """

    label: str
    files: tuple[Path, ...] = ()
    directories: tuple[Path, ...] = ()
    records: int = 0
    reset: Callable[[], None] | None = None


def is_link(path: Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def checked_path(path: Path, root: Path, *, allow_symlink: bool = False) -> Path:
    """Проверяет границы проекта и input_docs, не переходя по ссылкам.

    Файловую/каталожную symlink можно удалить только через unlink самой ссылки.
    Junction и ссылки в родительских каталогах всегда запрещены.
    """
    root = root.resolve()
    path = Path(os.path.abspath(path))
    protected = root / "data/input_docs"
    if path == root or not path.is_relative_to(root):
        raise ValueError("Путь очистки выходит за пределы проекта")
    if path.is_relative_to(protected):
        raise ValueError("Очистка input_docs запрещена")
    for parent in path.parents:
        if parent == root:
            break
        if is_link(parent):
            raise ValueError("Переход по ссылке или junction запрещён")
    if getattr(path, "is_junction", lambda: False)():
        raise ValueError("Очистка junction запрещена")
    if path.is_symlink():
        if not allow_symlink:
            raise ValueError("Ссылка вместо каталога или реестра запрещена")
    elif not path.resolve().is_relative_to(root):
        raise ValueError("Путь очистки выходит за пределы проекта")
    return path


def prepare_directory(root: Path, name: str) -> ResetStep:
    """Планирует удаление содержимого; сам каталог и input_docs остаются."""
    base = checked_path(root / name, root)
    files, directories = [], []

    def collect(directory: Path) -> None:
        checked_path(directory, root)
        for child in sorted(directory.iterdir()):
            if child == root / "data/input_docs":
                continue
            checked_path(child, root, allow_symlink=True)
            if child.is_symlink():
                files.append(child)  # Включая dangling links; никогда не читаем цель.
            elif child.is_dir():
                collect(child)
                directories.append(child)
            else:
                files.append(child)

    if base.exists():
        if not base.is_dir():
            raise ValueError("Вместо каталога результатов найден файл")
        collect(base)
    return ResetStep(name, tuple(files), tuple(directories))


def prepare_logs(root: Path) -> ResetStep:
    return prepare_directory(root, "logs")


def prepare_data(root: Path) -> ResetStep:
    # Новые этапы с результатами внутри data/ автоматически попадают в сброс.
    # В том числе retrieval/, evaluation/grounding/ и generation/ (ответы, проверка, цитаты).
    # Эталонная разметка experiments/retrieval/questions.json — исходник и сохраняется.
    return prepare_directory(root, "data")


def prepare_models(root: Path) -> ResetStep:
    return prepare_directory(root, "models")


def prepare_ollama(root: Path) -> ResetStep:
    if not (root / "models/ollama").exists():
        return ResetStep("Ollama")
    from src.generation.cleanup import prepare_reset
    return prepare_reset(root, ResetStep)


def prepare_qdrant(root: Path) -> ResetStep:
    # Без config/qdrant.yaml (например, в старом проекте) сервер не нужен.
    if not (root / "config/qdrant.yaml").exists():
        return ResetStep("Qdrant")
    from src.vectorstore.cleanup import prepare_reset

    return prepare_reset(root, ResetStep)


def prepare_registry(root: Path) -> ResetStep:
    path = checked_path(root / "registry.json", root)
    entries = 0
    if path.exists():
        if not path.is_file():
            raise ValueError("Вместо реестра найден каталог")
        try:
            registry = json.loads(path.read_text(encoding="utf-8-sig"))
            entries = len(registry) if isinstance(registry, dict) else 0
        except (ValueError, UnicodeError):
            logger.warning("Реестр повреждён | будет сброшен")

    def reset() -> None:
        write_json_atomic(checked_path(path, root), {})

    return ResetStep("registry.json", records=entries, reset=reset)


# Новые каталоги вне data/ и хранилища БД подключаются фабрикой ResetStep здесь.
# Все фабрики выполняются до первого удаления; в --dry-run reset не вызывается.
RESET_HANDLERS: tuple[Callable[[Path], ResetStep], ...] = (
    prepare_qdrant,
    prepare_ollama,
    prepare_logs,
    prepare_data,
    prepare_models,
    prepare_registry,
)


def clear_file(path: Path, root: Path) -> bool:
    """Удаляет файл; открытый лог очищает через его handler (нужно для Windows).

    Возвращает True, если файл остаётся открытым логом текущего процесса.
    Старые записи удаляются, новые сообщения сброса продолжают записываться.
    """
    path = checked_path(path, root, allow_symlink=True)
    handlers = [
        handler for handler in logging.getLogger("rag").handlers
        if isinstance(handler, logging.FileHandler)
        and Path(os.path.abspath(handler.baseFilename)) == path
    ]
    if handlers and not path.is_symlink():
        for handler in handlers:
            handler.acquire()
            try:
                handler.flush()
                if handler.stream is None:
                    raise OSError("Поток журнала закрыт")
                handler.stream.seek(0)
                handler.stream.truncate(0)
            finally:
                handler.release()
        return True
    path.unlink()
    return False


def run(dry_run: bool = False, root: Path = PROJECT_ROOT, *, vectorstore_config=None) -> dict:
    root = root.resolve()
    checked_path(root / "data", root)
    sources = root / "data/input_docs"
    if is_link(sources) or (sources.exists() and not sources.is_dir()):
        # Иначе input_docs может указывать на каталог, который мы собираемся удалить.
        raise ValueError("input_docs должен быть обычным каталогом")

    # Ошибка любой фабрики отменяет сброс до начала изменений.
    steps = []
    for prepare in RESET_HANDLERS:
        if prepare is prepare_qdrant and vectorstore_config is not None:
            from src.vectorstore.cleanup import prepare_reset
            steps.append(prepare_reset(root, ResetStep, vectorstore_config))
        else:
            steps.append(prepare(root))
    stats = {"files": 0, "records": 0, "errors": 0}
    logger.info("Предпросмотр сброса" if dry_run else "Старт полного сброса")
    for step in steps:
        cleared, errors, records = 0, 0, 0
        retained = set()

        def report_error(error: Exception) -> None:
            nonlocal errors
            errors += 1
            if errors == 1:
                log_error(logger, step.label, error)
            else:
                logger.debug("Ошибка сброса: %s", step.label, exc_info=True)

        for path in step.files:
            try:
                if not dry_run and clear_file(path, root):
                    retained.add(path)
                cleared += 1
            except (OSError, ValueError) as error:
                report_error(error)
        for path in step.directories:
            if any(file.is_relative_to(path) for file in retained):
                continue
            try:
                if not dry_run:
                    checked_path(path, root).rmdir()
            except (OSError, ValueError) as error:
                report_error(error)
        if step.reset is not None:
            try:
                if not dry_run:
                    step.reset()
                records = step.records
            except Exception as error:
                report_error(error)
        stats["files"] += cleared
        stats["records"] += records
        stats["errors"] += errors
        logger.info(
            "%s | %s файлов: %d | записей: %d | ошибок: %d",
            step.label, "к очистке" if dry_run else "очищено", cleared, records, errors,
        )
        # Если БД не сбросилась, оставляем локальные результаты для повторной попытки.
        if errors and step.label in {"Qdrant", "Ollama"}:
            logger.error("Сброс остановлен | локальные данные сохранены")
            break
    logger.info(
        "%s | файлов: %d | записей: %d | ошибок: %d",
        "Предпросмотр" if dry_run else "Готово", stats["files"], stats["records"], stats["errors"],
    )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Показать объём сброса без удаления данных")
    parser.add_argument("--vectorstore-config", help="Конфигурация Qdrant для сброса")
    args = parser.parse_args()
    try:
        return int(run(dry_run=args.dry_run, vectorstore_config=args.vectorstore_config)["errors"] > 0)
    except Exception as error:
        label = "Сброс системы"
        if getattr(error, "filename", None):
            path = Path(error.filename)
            try:
                label = path.relative_to(PROJECT_ROOT).as_posix()
            except ValueError:
                label = path.name
        log_error(logger, label, error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
