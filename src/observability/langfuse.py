"""Необязательная отправка настоящих вложенных spans в Langfuse (OTel SDK)."""
import hashlib
import logging
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

from src.common.logging import get_logger, log_error
from src.common.paths import PROJECT_ROOT
from src.common.storage import write_json_atomic

logger = get_logger("observability")
_ledger_lock = threading.Lock()

LABELS = {
    "rag-request": "Обработка вопроса", "embedding": "Векторизация вопроса · BGE-M3",
    "vector_search": "Поиск фрагментов · Qdrant", "prefilter": "Порог сходства и проверка фрагментов",
    "reranking": "Повторная оценка · MiniLM", "context_filter": "Фильтры и отбор контекста",
    "prompt": "Подготовка контекста для модели", "generation": "Генерация ответа · Qwen3.5",
    "grounding": "Проверка подтверждений и ссылок", "verification_llm": "Проверка ответа · Qwen3.5",
}


class ObservabilityError(Exception):
    pass


def settings(root=PROJECT_ROOT, *, require_enabled=False):
    # Только чтение: используется также фабрикой мастер-сброса.
    from dotenv import dotenv_values
    env = {**dotenv_values(Path(root) / ".env"), **os.environ}
    for key in ("LANGFUSE_ENABLED", "LANGFUSE_CAPTURE_CONTENT"):
        if str(env.get(key, "false")).lower() not in {"true", "false"}:
            raise ObservabilityError(f"Langfuse: {key} должен быть true или false")
    enabled = require_enabled or str(env.get("LANGFUSE_ENABLED", "false")).lower() == "true"
    capture = str(env.get("LANGFUSE_CAPTURE_CONTENT", "false")).lower() == "true"
    base = str(env.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")).rstrip("/")
    parts = urlsplit(base)
    if enabled and (parts.scheme not in {"https", "http"} or not parts.hostname or parts.username or parts.password
                    or parts.query or parts.fragment or parts.path.rstrip("/")
                    or (parts.scheme == "http" and parts.hostname not in {"localhost", "127.0.0.1", "::1"})):
        raise ObservabilityError("Langfuse: укажите HTTPS адрес сервера или HTTP localhost")
    public, secret = env.get("LANGFUSE_PUBLIC_KEY"), env.get("LANGFUSE_SECRET_KEY")
    if enabled and (not public or not secret or public.startswith("replace-") or secret.startswith("replace-")):
        raise ObservabilityError("Langfuse: заполните ключи проекта в .env")
    return {"enabled": enabled, "capture_content": capture, "base_url": base,
            "public_key": public, "secret_key": secret}


def project_key(config):
    return hashlib.sha256((config["base_url"] + "\0" + config["public_key"]).encode()).hexdigest()


def remember_trace(root, config, trace_id):
    import json
    path = Path(root) / "data/observability/traces.json"
    with _ledger_lock:
        rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        rows.append({"trace_id": trace_id, "project_key": project_key(config), "base_url": config["base_url"]})
        write_json_atomic(path, rows)


class Observation:
    def __init__(self, span, owner):
        self.span, self.owner, self.metadata = span, owner, {}

    def update(self, **values):
        self.metadata.update(values.get("metadata") or {})
        if not self.owner.config.get("capture_content"):
            values = {key: value for key, value in values.items() if key not in {"input", "output"}}
        if self.span is not None:
            try:
                self.span.update(**values)
            except Exception as error:
                self.owner.failed(error)


class LangfuseMonitor:
    def __init__(self, root=PROJECT_ROOT, client=None, config=None):
        self.root, self.client = Path(root), client
        self.state = "disabled"
        self.config = config or {"enabled": False, "capture_content": False}
        try:
            self.config = settings(root) if config is None else config
            if self.config["enabled"]:
                # Не позволяем сторонним HTTP/OTel логам захламлять консоль.
                for name in ("langfuse", "opentelemetry", "httpx", "httpcore"):
                    sdk_logger = logging.getLogger(name)
                    sdk_logger.handlers = [h for h in logging.getLogger("rag").handlers if isinstance(h, logging.FileHandler)]
                    sdk_logger.propagate = False
                    sdk_logger.setLevel(logging.WARNING)
                if client is None:
                    from langfuse import Langfuse
                    self.client = Langfuse(public_key=self.config["public_key"], secret_key=self.config["secret_key"],
                                           base_url=self.config["base_url"], timeout=5, environment="cooking-lab2-assistant")
                if not self.client.auth_check():
                    raise ObservabilityError("Langfuse: проверьте адрес и ключи проекта")
                self.state = "connected"
                logger.info("Langfuse | подключён | тексты: %s", "да" if self.config["capture_content"] else "нет")
            else:
                logger.info("Langfuse | отключён | настройка: .env")
        except Exception as error:
            self.failed(error)

    def failed(self, error):
        if self.state != "unavailable":
            log_error(logger, "Langfuse | трассировка недоступна", error)
        self.state = "unavailable"

    def public_status(self):
        return {"state": self.state, "capture_content": self.config.get("capture_content", False)}

    def observer(self, emit, cancelled=lambda: False):
        return RequestObserver(self, emit, cancelled)

    def close(self):
        if self.client is not None:
            try:
                self.client.shutdown()
            except Exception as error:
                self.failed(error)


class RequestCancelled(Exception):
    pass


class RequestObserver:
    def __init__(self, monitor, emit, cancelled):
        self.monitor, self.emit, self.cancelled = monitor, emit, cancelled
        self.config = monitor.config
        self.trace_id, self.trace_url = None, None

    def failed(self, error):
        self.monitor.failed(error)

    @contextmanager
    def stage(self, name, **values):
        if self.cancelled():
            raise RequestCancelled()
        started = perf_counter()
        self.emit({"name": name, "label": LABELS.get(name, name), "status": "running"})
        manager, span = None, None
        if not self.config.get("capture_content"):
            values = {key: value for key, value in values.items() if key not in {"input", "output"}}
        if self.monitor.state == "connected":
            try:
                if name == "rag-request":
                    self.trace_id = uuid4().hex
                    # Сначала локальный реестр: сброс сможет удалить даже незавершённую трассу.
                    remember_trace(self.monitor.root, self.config, self.trace_id)
                    values["trace_context"] = {"trace_id": self.trace_id}
                manager = self.monitor.client.start_as_current_observation(name=name, **values)
                span = manager.__enter__()
                if name == "rag-request":
                    self.trace_url = self.monitor.client.get_trace_url(trace_id=self.trace_id)
            except Exception as error:
                self.failed(error)
        observation = Observation(span, self)
        status = "done"
        try:
            yield observation
        except BaseException as error:
            status = "cancelled" if isinstance(error, RequestCancelled) else "error"
            observation.update(level="ERROR", status_message=type(error).__name__)
            raise
        finally:
            if manager is not None and span is not None:
                try:
                    manager.__exit__(None, None, None)
                except Exception as error:
                    self.failed(error)
            self.emit({"name": name, "label": LABELS.get(name, name), "status": status,
                       "seconds": round(perf_counter() - started, 3), "metadata": observation.metadata})

    def flush(self):
        if self.monitor.state == "connected":
            try:
                self.monitor.client.flush()
            except Exception as error:
                self.failed(error)
