"""HTTP plumbing, private DB, transactional outbox and idempotent event delivery."""
import asyncio
import contextlib
import json
import os
import re
import time
import socket
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import Column, Float, Integer, JSON, String, Table, create_engine, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.common.logging import get_logger, log_error, request_id_context
from shared.security import secret


class Runtime:
    def __init__(self, name, metadata, database_url=None, messaging=None):
        self.name = name
        self.logger = get_logger(name)
        url = database_url or os.environ.get(f"{name.upper()}_DATABASE_URL") or os.environ.get("DATABASE_URL")
        if not url:
            Path("data/services").mkdir(parents=True, exist_ok=True)
            url = f"sqlite:///data/services/{name}.db"
        options = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            options["connect_args"] = {"check_same_thread": False, "timeout": 30}
            if url in {"sqlite://", "sqlite:///:memory:"}:
                options["poolclass"] = StaticPool
        self.engine = create_engine(url, **options)
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)
        self.metadata = metadata
        # Tables are attached once to the service's OWN metadata.
        self.outbox = Table("outbox", metadata, Column("id", String(36), primary_key=True),
                            Column("routing_key", String(80)), Column("body", JSON),
                            Column("attempts", Integer, default=0), Column("next_at", Float, default=0),
                            extend_existing=True)
        self.inbox = Table("inbox", metadata, Column("id", String(36), primary_key=True), extend_existing=True)
        self.dead = Table("dead_events", metadata, Column("id", String(36), primary_key=True),
                          Column("body", JSON), Column("error", String(100)), extend_existing=True)
        self.messaging = (os.environ.get("MESSAGING_ENABLED", "true").lower() == "true") if messaging is None else messaging
        self.broker_ready = False
        self.consumer_ready = False
        self.tasks = []
        self.handler = None
        self.routes = []
        self.connection = self.channel = self.exchange = None
        self.hooks = []
        self.startup_actions = []

    def emit(self, db, kind, payload):
        event_id = str(uuid4())
        body = {"id": event_id, "type": kind, "schema_version": 1, "payload": payload,
                "request_id": request_id_context.get(), "created_at": time.time()}
        db.execute(self.outbox.insert().values(id=event_id, routing_key=kind, body=body, attempts=0, next_at=0))
        return event_id

    def consume(self, body):
        if body.get("schema_version") != 1 or body.get("type") not in self.routes:
            raise ValueError("unsupported event contract")
        event_id = str(body["id"])
        token = request_id_context.set(str(body.get("request_id", "event"))[:64])
        try:
            with self.sessions.begin() as db:
                if db.execute(select(self.inbox).where(self.inbox.c.id == event_id)).first():
                    return False
                self.handler(db, body)
                db.execute(self.inbox.insert().values(id=event_id))
            self.logger.debug("Событие | %s | обработано", body["type"])
            return True
        finally:
            request_id_context.reset(token)

    async def _consume_message(self, message):
        for attempt in range(3):
            try:
                body = json.loads(message.body)
                await asyncio.to_thread(self.consume, body)
                await message.ack()
                return
            except Exception as error:
                if attempt == 2:
                    log_error(self.logger, "Событие | отложено в DLQ", error)
                    await message.reject(requeue=False)
                else:
                    await asyncio.sleep(0.2 * 2 ** attempt)

    async def _connect(self):
        import aio_pika
        self.connection = await aio_pika.connect_robust(os.environ.get("RABBITMQ_URL", "amqp://guest:guest@127.0.0.1/"), timeout=5)
        self.channel = await self.connection.channel(publisher_confirms=True)
        await self.channel.set_qos(prefetch_count=1)
        self.exchange = await self.channel.declare_exchange("cooking.events", aio_pika.ExchangeType.TOPIC, durable=True)
        dead = await self.channel.declare_exchange("cooking.dead", aio_pika.ExchangeType.DIRECT, durable=True)
        # Producers provision durable subscriptions too: even a consumer that has
        # never started gets its events; initial startup ordering cannot lose them.
        subscriptions = {"assistant": ["RecipeUpdated", "RecipeDeleted"], "shopping": ["MealPlanUpdated"]}
        for subscriber, routes in subscriptions.items():
            dlq = await self.channel.declare_queue(f"{subscriber}.dead", durable=True)
            await dlq.bind(dead, routing_key=subscriber)
            queue = await self.channel.declare_queue(f"{subscriber}.events", durable=True,
                arguments={"x-dead-letter-exchange": "cooking.dead", "x-dead-letter-routing-key": subscriber})
            for route in routes:
                await queue.bind(self.exchange, route)
            if subscriber == self.name:
                await queue.consume(self._consume_message)
        self.broker_ready = self.consumer_ready = True

    def pending(self):
        with self.sessions() as db:
            return [dict(r._mapping) for r in db.execute(select(self.outbox).where(self.outbox.c.next_at <= time.time()).limit(20))]

    async def _broker_loop(self):
        import aio_pika
        warned = False
        while True:
            try:
                if not self.connection or self.connection.is_closed:
                    await self._connect()
                    self.logger.info("RabbitMQ | подключён")
                self.broker_ready = self.connection.connected.is_set() and not self.channel.is_closed
                for row in await asyncio.to_thread(self.pending):
                    try:
                        await self.exchange.publish(aio_pika.Message(
                            json.dumps(row["body"], ensure_ascii=False).encode(), message_id=row["id"],
                            delivery_mode=aio_pika.DeliveryMode.PERSISTENT, content_type="application/json"),
                            routing_key=row["routing_key"], mandatory=False, timeout=5)
                        with self.sessions.begin() as db:
                            db.execute(self.outbox.delete().where(self.outbox.c.id == row["id"]))
                    except Exception:
                        with self.sessions.begin() as db:
                            db.execute(self.outbox.update().where(self.outbox.c.id == row["id"]).values(
                                attempts=row["attempts"] + 1, next_at=time.time() + min(60, 2 ** min(row["attempts"], 5))))
                        raise
                warned = False
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.broker_ready = False
                if not warned:
                    log_error(self.logger, "RabbitMQ | повтор подключения", error)
                warned = True
            await asyncio.sleep(1)

    async def start(self):
        secret("JWT_SECRET")
        secret("INTERNAL_SERVICE_KEY")
        self.metadata.create_all(self.engine)
        for action in self.startup_actions:
            await asyncio.to_thread(action)
        if self.messaging:
            self.tasks.append(asyncio.create_task(self._broker_loop()))
        for hook in self.hooks:
            self.tasks.append(asyncio.create_task(hook()))
        self.logger.info("Старт | API и БД готовы")

    async def stop(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        if self.connection:
            await self.connection.close()
        self.engine.dispose()


def service_app(runtime):
    @asynccontextmanager
    async def lifespan(app):
        await runtime.start()
        try:
            yield
        finally:
            await runtime.stop()

    app = FastAPI(title=f"Cooking · {runtime.name}", version="2.0.0", lifespan=lifespan)
    app.state.runtime = runtime

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        rid = request.headers.get("x-request-id", "")
        rid = rid if re.fullmatch(r"[a-zA-Z0-9_-]{8,64}", rid) else uuid4().hex
        token = request_id_context.set(rid)
        started = time.perf_counter()
        try:
            if int(request.headers.get("content-length", "0")) > 2_000_000:
                response = JSONResponse({"error": "Слишком большой запрос", "request_id": rid}, status_code=413)
            else:
                response = await call_next(request)
            response.headers["x-request-id"] = rid
            response.headers["x-service-instance"] = os.environ.get("POD_NAME", socket.gethostname())
            polling = request.method == "GET" and (request.url.path.startswith(("/assistant/queries/", "/imports/")) or request.url.path == "/assistant/status")
            if request.url.path not in {"/health", "/ready"} and not polling:
                runtime.logger.info("%s %s | %d | %.3f с", request.method,
                                    getattr(request.scope.get("route"), "path", "/unknown"), response.status_code,
                                    time.perf_counter() - started)
            return response
        finally:
            request_id_context.reset(token)

    @app.exception_handler(StarletteHTTPException)
    async def expected(request, error):
        return JSONResponse({"error": error.detail, "request_id": request_id_context.get()},
                            status_code=error.status_code, headers=error.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid(request, error):
        fields = [".".join(map(str, item["loc"])) for item in error.errors()]
        return JSONResponse({"error": "Проверьте входные данные", "fields": fields,
                             "request_id": request_id_context.get()}, status_code=422)

    @app.exception_handler(SQLAlchemyError)
    async def database_error(request, error):
        log_error(runtime.logger, "База данных | ошибка операции", error)
        return JSONResponse({"error": "Конфликт данных" if isinstance(error, IntegrityError) else "База временно недоступна",
                             "request_id": request_id_context.get()}, status_code=409 if isinstance(error, IntegrityError) else 503)

    @app.exception_handler(Exception)
    async def unexpected(request, error):
        log_error(runtime.logger, "Запрос | ошибка", error)
        return JSONResponse({"error": "Внутренняя ошибка сервиса", "request_id": request_id_context.get()}, status_code=500)

    @app.get("/health", tags=["system"])
    def health():
        return {"service": runtime.name, "status": "alive", "instance": os.environ.get("POD_NAME", socket.gethostname())}

    @app.get("/ready", tags=["system"])
    def ready():
        try:
            with runtime.engine.connect() as db:
                db.execute(text("SELECT 1"))
            if runtime.messaging and not runtime.broker_ready:
                raise HTTPException(503, "Ожидается RabbitMQ")
            return {"service": runtime.name, "status": "ready"}
        except SQLAlchemyError:
            raise HTTPException(503, "База недоступна") from None

    return app


def remote_json(url, *, method="GET", payload=None):
    """Only configured service URLs; request ID crosses HTTP boundaries."""
    try:
        response = httpx.request(method, url, json=payload, timeout=5, trust_env=False,
                                 headers={"X-Service-Key": secret("INTERNAL_SERVICE_KEY"),
                                          "X-Request-ID": request_id_context.get()})
        if response.status_code == 404:
            raise HTTPException(422, "Рецепт не найден")
        response.raise_for_status()
        return response.json()
    except httpx.TimeoutException:
        raise HTTPException(504, "Зависимый сервис не ответил вовремя") from None
    except httpx.HTTPError:
        raise HTTPException(503, "Зависимый сервис временно недоступен") from None
