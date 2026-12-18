import logging
import sys
import json
import os
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from .paths import PROJECT_ROOT

request_id_context = ContextVar("request_id", default="-")


class StructuredFormatter(logging.Formatter):
    def format(self, record):
        item = {"timestamp": datetime.now(timezone.utc).isoformat(),
                "service": os.environ.get("SERVICE_NAME", record.name.rsplit(".", 1)[-1]), "level": record.levelname,
                "stage": record.name.rsplit(".", 1)[-1],
                "request_id": request_id_context.get(), "message": record.getMessage()}
        if record.exc_info:
            item["details"] = self.formatException(record.exc_info)
        return json.dumps(item, ensure_ascii=False)

STAGE_NAMES = {
    "grabber": "сбор", "preprocessing": "очистка", "pipeline": "pipeline",
    "purge": "сброс", "chunking": "чанки", "embeddings": "векторы", "vectorstore": "база",
    "retriever": "поиск", "reranking": "reranker", "evaluation": "оценка", "generation": "ответ",
    "web": "web", "observability": "трассы",
}


class CompactFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        levels = {logging.DEBUG: "DEBUG", logging.INFO: "INFO", logging.WARNING: "WARN", logging.ERROR: "ERROR"}
        stage = STAGE_NAMES.get(record.name.rsplit(".", 1)[-1], os.environ.get("SERVICE_NAME", record.name.rsplit(".", 1)[-1]))
        message = " ".join(record.getMessage().split())
        if "Traceback (most recent call last)" in message:
            message = "Ошибка сервера | подробности в файловом журнале"
        if len(message) > 180:
            message = message[:177] + "..."
        stamp = datetime.now().strftime("%H:%M:%S")
        return f"{stamp} | {levels.get(record.levelno, 'ERROR'):<5} | {stage:<12} | {request_id_context.get()[:8]} | {message}"


def get_logger(stage: str = "pipeline") -> logging.Logger:
    root = logging.getLogger("rag")
    if not root.handlers:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        root.setLevel(logging.DEBUG)
        root.propagate = False
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(logging.INFO)
        console.setFormatter(CompactFormatter())
        root.addHandler(console)
        log_path = Path(os.environ.get("LOG_DIR", str(PROJECT_ROOT / "logs"))) / (os.environ.get("SERVICE_NAME", "pipeline") + ".log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(StructuredFormatter())
        root.addHandler(file_handler)
        # Uvicorn's default console formatter would print long exception traces.
        # Its startup/errors use the same compact console and detailed JSON file.
        for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
            server_logger = logging.getLogger(name)
            server_logger.handlers = list(root.handlers)
            server_logger.propagate = False
            server_logger.setLevel(logging.DEBUG)
    return root.getChild(stage)


def source_label(source: str) -> str:
    if source.startswith(("https://", "http://")):
        parts = urlsplit(source)
        label = f"{parts.netloc}/{Path(parts.path).name}".rstrip("/")
    else:
        label = Path(source).name
    return label if len(label) <= 55 else label[:52] + "..."


def brief_error(error: Exception) -> str:
    if isinstance(error, FileNotFoundError):
        return "файл не найден"
    if isinstance(error, PermissionError):
        return "нет доступа к файлу"
    if type(error).__name__ in {
        "SourceNotFoundError", "SourceUnavailableError", "SourceForbiddenError",
        "ParsingError", "ConversionError", "ChunkingError", "EmbeddingError", "VectorStoreError",
        "RetrievalError", "RerankingError", "EvaluationError", "GenerationError",
        "WebError", "ObservabilityError",
    }:
        return str(error).splitlines()[0][:100]
    if isinstance(error, ValueError):
        return "неверные или повреждённые данные"
    return type(error).__name__


def log_error(logger: logging.Logger, label: str, error: Exception) -> None:
    logger.error("%s | %s", label, brief_error(error))
    logger.debug("Подробности ошибки: %s", label, exc_info=True)
