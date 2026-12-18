"""Один ML worker, ограниченная очередь, временные сессии без записи диалогов."""
import copy
import queue
import threading
import time
from uuid import uuid4

from src.common.logging import brief_error, get_logger, log_error
from src.common.progress import observing, stage
from src.observability.langfuse import LangfuseMonitor, RequestCancelled
from .engine import RagEngine, WebError

logger = get_logger("web")


class ApiError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message


class ChatService:
    def __init__(self, config, *, engine=None, monitor=None):
        self.config = config
        self.engine = engine if engine is not None else RagEngine(config)
        self.monitor = monitor
        self.lock = threading.RLock()
        self.sessions = {}
        self.jobs = queue.Queue(maxsize=config["max_pending_requests"])
        self.stopping = threading.Event()
        self.state, self.message = "initializing", "Подготовка системы"
        self.init_events = []
        self.thread = threading.Thread(target=self._worker, name="rag-worker", daemon=True)

    def start(self):
        self.thread.start()

    def _progress(self, message):
        with self.lock:
            self.message = message
            self.init_events.append(message)
        logger.info("Инициализация | %s", message)

    def _expire(self):
        now = time.monotonic()
        for token, session in list(self.sessions.items()):
            if now - session["seen"] > self.config["session_ttl_seconds"]:
                del self.sessions[token]

    def status(self):
        with self.lock:
            self._expire()
            return {"state": self.state, "message": self.message, "steps": list(self.init_events),
                    "method": self.config["method"],
                    "langfuse": self.monitor.public_status() if self.monitor else {"state": "initializing", "capture_content": False}}

    def create_session(self):
        with self.lock:
            self._expire()
            if len(self.sessions) >= self.config["max_sessions"]:
                raise ApiError(429, "Открыто слишком много вкладок; закройте лишние и подождите")
            token = uuid4().hex
            self.sessions[token] = {"seen": time.monotonic(), "active": False, "request_id": None,
                                    "events": [], "result": None, "error": None}
            return {"session_id": token}

    def _session(self, token):
        self._expire()
        if token not in self.sessions:
            raise ApiError(404, "Сессия завершена; обновите страницу")
        session = self.sessions[token]
        session["seen"] = time.monotonic()
        return session

    def submit(self, token, query):
        if not isinstance(query, str) or not query.strip() or len(query) > self.config["max_query_chars"]:
            raise ApiError(400, f"Введите вопрос длиной до {self.config['max_query_chars']} символов")
        with self.lock:
            session = self._session(token)
            if self.state != "ready":
                raise ApiError(503, "Система ещё не готова; проверьте статус инициализации")
            if session["active"]:
                raise ApiError(409, "Дождитесь ответа на предыдущий вопрос")
            if self.jobs.full():
                raise ApiError(429, "Очередь заполнена; повторите немного позже")
            request_id = uuid4().hex
            session.update(active=True, request_id=request_id, events=[
                {"name": "queue", "label": "Ожидание свободной модели", "status": "running"}], result=None, error=None)
            self.jobs.put_nowait((token, request_id, query.strip()))
            return {"request_id": request_id}

    def poll(self, token):
        with self.lock:
            session = self._session(token)
            return copy.deepcopy({key: session[key] for key in ("active", "request_id", "events", "result", "error")})

    def delete(self, token):
        with self.lock:
            self.sessions.pop(token, None)

    def _cancelled(self, token):
        with self.lock:
            self._expire()
            return self.stopping.is_set() or token not in self.sessions

    def _emit(self, token, event):
        with self.lock:
            if token in self.sessions:
                self.sessions[token]["events"].append(event)

    def _worker(self):
        try:
            self.monitor = self.monitor if self.monitor is not None else LangfuseMonitor()
            self.engine.initialize(self._progress)
            with self.lock:
                self.state = "ready"
            while not self.stopping.is_set():
                try:
                    token, request_id, query = self.jobs.get(timeout=1)
                except queue.Empty:
                    with self.lock:
                        self._expire()
                    continue
                try:
                    if self._cancelled(token):
                        continue
                    started = time.monotonic()
                    self._emit(token, {"name": "queue", "label": "Модель свободна", "status": "done"})
                    observer = self.monitor.observer(lambda event: self._emit(token, event), lambda: self._cancelled(token))
                    with observing(observer), stage("rag-request", input=query,
                                                   metadata={"method": self.config["method"], "request_id": request_id}) as root:
                        result = self.engine.answer(query)
                        root.update(output=result["answer"], metadata={"status": result["status"], **result.get("retrieval", {})})
                    observer.flush()
                    result.update(trace_id=observer.trace_id, trace_url=observer.trace_url,
                                  langfuse=self.monitor.public_status(), seconds=round(time.monotonic() - started, 2))
                    with self.lock:
                        if not self._cancelled(token):
                            self.sessions[token].update(active=False, result=result)
                    logger.info("Запрос %s | %s | %.1f с | ошибок: 0", request_id[:8], result["status"], result["seconds"])
                except RequestCancelled:
                    logger.info("Запрос %s | вкладка закрыта", request_id[:8])
                except Exception as error:
                    log_error(logger, "Запрос " + request_id[:8], error)
                    with self.lock:
                        if token in self.sessions:
                            self.sessions[token].update(active=False, error=brief_error(error))
                finally:
                    # Тексты вопросов и большие промежуточные отчёты не удерживаем после работы.
                    query = result = observer = root = None
                    self.jobs.task_done()
        except Exception as error:
            log_error(logger, "Инициализация UI", error)
            with self.lock:
                self.state, self.message = "error", brief_error(error)
        finally:
            self.engine.close()
            if self.monitor:
                self.monitor.close()

    def close(self):
        self.stopping.set()
        with self.lock:
            self.sessions.clear()
        if self.thread.is_alive():
            self.thread.join(timeout=3)
