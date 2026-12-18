import asyncio
import os
import time
from uuid import uuid4

from fastapi import Depends, HTTPException
from sqlalchemy import Boolean, Column, Float, Integer, JSON, String, select
from sqlalchemy.orm import declarative_base

from shared.contracts import AskInput
from shared.runtime import Runtime, remote_json, service_app
from shared.security import administrator, authenticated
from src.common.logging import log_error, request_id_context

Base = declarative_base()


class RecipeReplica(Base):
    __tablename__ = "recipe_replica"
    id = Column(String(80), primary_key=True)
    version = Column(Integer, nullable=False)
    deleted = Column(Boolean, nullable=False)
    data = Column(JSON, nullable=False)


class IndexState(Base):
    __tablename__ = "index_state"
    id = Column(Integer, primary_key=True)
    revision = Column(Integer, nullable=False)
    indexed_revision = Column(Integer, nullable=False)


class AnswerJob(Base):
    __tablename__ = "answer_jobs"
    id = Column(String(36), primary_key=True)
    owner_id = Column(String(36), nullable=False, index=True)
    query = Column(String(1000), nullable=False)
    context_k = Column(Integer, nullable=False)
    request_id = Column(String(64), nullable=False)
    status = Column(String(20), nullable=False)
    result = Column(JSON, nullable=True)
    created_at = Column(Float, nullable=False)
    expires_at = Column(Float, nullable=False)


def create_app(database_url=None, messaging=None, workers=True, mode=None, adapter_factory=None, indexer=None):
    runtime = Runtime("assistant", Base.metadata, database_url, messaging)
    app = service_app(runtime)
    app.state.mode = mode or os.environ.get("ASSISTANT_MODE", "disabled")
    if app.state.mode not in {"disabled", "rag"}:
        raise ValueError("ASSISTANT_MODE must be rag or disabled")
    app.state.index_status = "disabled" if app.state.mode == "disabled" else "waiting_for_recipes"
    app.state.index_error = None
    app.state.model_status = "not_loaded"
    app.state.adapter = None
    runtime.routes = ["RecipeUpdated", "RecipeDeleted"]

    def handle(db, event):
        data = event["payload"]
        row = db.get(RecipeReplica, data["id"])
        if row and row.version >= data["version"]:
            return
        if row:
            row.version, row.deleted, row.data = data["version"], data.get("deleted", False), data
        else:
            db.add(RecipeReplica(id=data["id"], version=data["version"], deleted=data.get("deleted", False), data=data))
        state = db.get(IndexState, 1)
        if state:
            state.revision += 1
        else:
            db.add(IndexState(id=1, revision=1, indexed_revision=-1))

    runtime.handler = handle

    @app.get("/assistant/status")
    def status(actor=Depends(authenticated)):
        with runtime.sessions() as db:
            state = db.get(IndexState, 1)
            synchronized = state is not None and state.revision == state.indexed_revision
            return {"mode": app.state.mode, "index_status": app.state.index_status,
                    "index_error": app.state.index_error, "model_status": app.state.model_status,
                    "synchronized": synchronized,
                    "langfuse": app.state.adapter.monitor.public_status() if app.state.adapter and hasattr(app.state.adapter, "monitor") else {"state": "initializing"}}

    @app.post("/assistant/reconcile", status_code=202)
    def reconcile(actor=Depends(administrator)):
        # Explicit recovery after a lost queue/initial migration; REST snapshot, never another DB.
        rows = remote_json(os.environ.get("RECIPES_URL", "http://127.0.0.1:8102") + "/internal/recipes")
        with runtime.sessions.begin() as db:
            for data in rows:
                handle(db, {"payload": data})
            state = db.get(IndexState, 1)
            if state:
                state.indexed_revision = -1
        return {"recipes": len(rows), "status": "scheduled"}

    @app.post("/assistant/queries", status_code=202)
    def ask(data: AskInput, actor=Depends(authenticated)):
        if app.state.mode != "rag":
            raise HTTPException(503, "Помощник выключен: запустите профиль rag по README")
        with runtime.sessions.begin() as db:
            state = db.get(IndexState, 1)
            if not state or state.revision != state.indexed_revision or app.state.index_status != "ready":
                raise HTTPException(503, "Индекс ещё не готов; проверьте статус помощника")
            active = list(db.scalars(select(AnswerJob).where(AnswerJob.status.in_(["queued", "running"]))))
            if len(active) >= 4 or any(job.owner_id == actor["sub"] for job in active):
                raise HTTPException(429, "Дождитесь завершения предыдущих запросов")
            now = time.time()
            job = AnswerJob(id=str(uuid4()), owner_id=actor["sub"], query=data.query, context_k=data.context_k,
                            request_id=request_id_context.get(), status="queued", created_at=now, expires_at=now + 1800)
            db.add(job)
            return {"id": job.id, "status": job.status}

    @app.get("/assistant/queries/{job_id}")
    def answer_status(job_id: str, actor=Depends(authenticated)):
        with runtime.sessions() as db:
            job = db.get(AnswerJob, job_id)
            if not job or job.owner_id != actor["sub"] or job.expires_at < time.time():
                raise HTTPException(404, "Запрос не найден или истёк")
            return {"id": job.id, "status": job.status, "result": job.result}

    @app.delete("/assistant/queries/{job_id}", status_code=204)
    def forget(job_id: str, actor=Depends(authenticated)):
        with runtime.sessions.begin() as db:
            job = db.get(AnswerJob, job_id)
            if job and job.owner_id == actor["sub"]:
                db.delete(job)

    def run_answer(job_id):
        with runtime.sessions() as db:
            job = db.get(AnswerJob, job_id)
            query, context_k, rid = job.query, job.context_k, job.request_id
        token = request_id_context.set(rid)
        try:
            if app.state.adapter is None:
                from services.assistant.rag import RagAdapter
                app.state.adapter = (adapter_factory or RagAdapter)()
            app.state.model_status = "working"
            result = app.state.adapter.answer(query, context_k, rid)
            app.state.model_status = "ready"
            with runtime.sessions.begin() as db:
                job = db.get(AnswerJob, job_id)
                if job:
                    job.result, job.status, job.query = result, "completed", ""
            runtime.logger.info("Ответ | готов | источников: %d | ошибок: 0", len(result.get("sources", [])))
        except Exception as error:
            app.state.model_status = "error"
            log_error(runtime.logger, "Ответ | ошибка", error)
            with runtime.sessions.begin() as db:
                job = db.get(AnswerJob, job_id)
                if job:
                    job.result, job.status, job.query = {"error": "Модель недоступна или не прошла проверка ответа"}, "failed", ""
        finally:
            request_id_context.reset(token)

    def reindex(revision, recipes):
        from services.assistant.rag import index_documents
        (indexer or index_documents)(recipes)
        with runtime.sessions.begin() as db:
            state = db.get(IndexState, 1)
            state.indexed_revision = revision

    async def worker():
        with runtime.sessions.begin() as db:
            for job in db.scalars(select(AnswerJob).where(AnswerJob.status == "running")):
                job.status, job.query, job.result = "failed", "", {"error": "Обработка прервана перезапуском; повторите вопрос"}
        last_index_attempt = 0
        while True:
            with runtime.sessions.begin() as db:
                db.query(AnswerJob).filter(AnswerJob.expires_at < time.time()).delete(synchronize_session=False)
                state = db.get(IndexState, 1)
                revision = state.revision if state else 0
                dirty = state is not None and state.revision != state.indexed_revision
                recipes = [{"data": row.data} for row in db.scalars(select(RecipeReplica).where(RecipeReplica.deleted.is_(False)))]
            if app.state.mode == "rag" and dirty and time.time() - last_index_attempt >= 10:
                app.state.index_status, app.state.index_error = "indexing", None
                try:
                    await asyncio.to_thread(reindex, revision, recipes)
                    app.state.index_status = "ready" if recipes else "empty"
                except Exception as error:
                    app.state.index_status, app.state.index_error = "error", type(error).__name__
                    log_error(runtime.logger, "Индексация", error)
                last_index_attempt = time.time()
            elif app.state.mode == "rag" and state and not dirty and recipes:
                app.state.index_status = "ready"
            job_id = None
            if app.state.mode == "rag" and app.state.index_status == "ready" and not dirty:
                with runtime.sessions.begin() as db:
                    job = db.scalar(select(AnswerJob).where(AnswerJob.status == "queued").order_by(AnswerJob.created_at).limit(1))
                    if job:
                        job.status, job_id = "running", job.id
            if job_id:
                await asyncio.to_thread(run_answer, job_id)
            await asyncio.sleep(0.5)

    if workers:
        runtime.hooks.append(worker)
    app.state.run_answer = run_answer
    return app


app = create_app()
