import asyncio
import json
import os
import time
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import Depends, HTTPException, Query
from pydantic import Field
from sqlalchemy import Boolean, Column, Float, Integer, JSON, String, Text, select
from sqlalchemy.orm import declarative_base

from shared.contracts import Contract, RecipeInput, ingredients_from_text
from shared.runtime import Runtime, service_app
from shared.security import administrator, authenticated, internal
from src.common.logging import log_error

Base = declarative_base()


class Recipe(Base):
    __tablename__ = "recipes"
    id = Column(String(80), primary_key=True)
    title = Column(String(250), nullable=False)
    content = Column(Text, nullable=False)
    servings = Column(Integer, nullable=False)
    ingredients = Column(JSON, nullable=False)
    source = Column(Text, nullable=False)
    source_type = Column(String(12), nullable=False)
    provenance = Column(JSON, nullable=False)
    version = Column(Integer, nullable=False)
    deleted = Column(Boolean, default=False, nullable=False)


class ImportJob(Base):
    __tablename__ = "import_jobs"
    id = Column(String(36), primary_key=True)
    source = Column(String(20), nullable=False)
    status = Column(String(20), nullable=False)
    result = Column(JSON, nullable=True)
    created_at = Column(Float, default=time.time)


class ImportInput(Contract):
    source: Literal["seed", "input_docs", "configured_web"] = "seed"


def serialize(row):
    return {k: getattr(row, k) for k in ("id", "title", "content", "servings", "ingredients", "source",
                                         "source_type", "provenance", "version", "deleted")}


def create_app(database_url=None, messaging=None, workers=True):
    runtime = Runtime("recipes", Base.metadata, database_url, messaging)
    app = service_app(runtime)

    def save(db, data, recipe_id=None):
        row = db.get(Recipe, recipe_id, with_for_update=True) if recipe_id else None
        values = data.model_dump(mode="json")
        if row:
            changed = any(getattr(row, key) != value for key, value in values.items() if key != "provenance") or row.deleted
            if not changed:
                row.provenance = values["provenance"]
                return row, False
            for key, value in values.items():
                setattr(row, key, value)
            row.version += 1
            row.deleted = False
        else:
            row = Recipe(id=recipe_id or str(uuid4()), **values, version=1, deleted=False)
            db.add(row)
        db.flush()
        runtime.emit(db, "RecipeUpdated", serialize(row))
        return row, True

    @app.get("/recipes")
    def list_recipes(q: str = Query(default="", max_length=150), offset: int = Query(default=0, ge=0),
                     limit: int = Query(default=50, ge=1, le=100), actor=Depends(authenticated)):
        with runtime.sessions() as db:
            stmt = select(Recipe).where(Recipe.deleted.is_(False)).order_by(Recipe.title, Recipe.id)
            if q:
                stmt = stmt.where(Recipe.title.icontains(q, autoescape=True))
            return [serialize(row) for row in db.scalars(stmt.offset(offset).limit(limit))]

    def get_recipe(recipe_id):
        with runtime.sessions() as db:
            row = db.get(Recipe, recipe_id, with_for_update=True)
            if not row or row.deleted:
                raise HTTPException(404, "Рецепт не найден")
            return serialize(row)

    @app.get("/recipes/{recipe_id}")
    def read(recipe_id: str, actor=Depends(authenticated)):
        return get_recipe(recipe_id)

    @app.get("/internal/recipes/{recipe_id}", dependencies=[Depends(internal)])
    def internal_read(recipe_id: str):
        return get_recipe(recipe_id)

    @app.get("/internal/recipes", dependencies=[Depends(internal)])
    def snapshot():
        with runtime.sessions() as db:
            return [serialize(row) for row in db.scalars(select(Recipe).order_by(Recipe.id))]

    @app.post("/recipes", status_code=201)
    def create(data: RecipeInput, actor=Depends(administrator)):
        with runtime.sessions.begin() as db:
            row, _ = save(db, data)
            return serialize(row)

    @app.put("/recipes/{recipe_id}")
    def update(recipe_id: str, data: RecipeInput, actor=Depends(administrator)):
        with runtime.sessions.begin() as db:
            if not db.get(Recipe, recipe_id):
                raise HTTPException(404, "Рецепт не найден")
            row, _ = save(db, data, recipe_id)
            return serialize(row)

    @app.delete("/recipes/{recipe_id}", status_code=204)
    def delete(recipe_id: str, actor=Depends(administrator)):
        with runtime.sessions.begin() as db:
            row = db.get(Recipe, recipe_id)
            if not row or row.deleted:
                raise HTTPException(404, "Рецепт не найден")
            row.deleted, row.version = True, row.version + 1
            runtime.emit(db, "RecipeDeleted", serialize(row))

    @app.post("/imports", status_code=202)
    def start_import(data: ImportInput, actor=Depends(administrator)):
        with runtime.sessions.begin() as db:
            row = ImportJob(id=str(uuid4()), source=data.source, status="queued")
            db.add(row)
            return {"id": row.id, "status": row.status}

    @app.get("/imports/{job_id}")
    def import_status(job_id: str, actor=Depends(administrator)):
        with runtime.sessions() as db:
            row = db.get(ImportJob, job_id)
            if not row:
                raise HTTPException(404, "Задание не найдено")
            return {"id": row.id, "status": row.status, "result": row.result}

    def process_import(job_id):
        with runtime.sessions() as db:
            source = db.get(ImportJob, job_id).source
        try:
            path = Path("infrastructure/seed/documents.jsonl")
            if source != "seed":
                from src.grabber.run_grabber import run as grab
                from src.preprocessing.run_preprocessing import run as preprocess
                result = grab(registry_path="data/import/registry.json", local_only=source == "input_docs")
                if result.get("errors", 0):
                    raise RuntimeError("Импорт источников завершён с ошибками")
                result = preprocess(registry_path="data/import/registry.json")
                if result.get("errors", 0):
                    raise RuntimeError("Предобработка завершена с ошибками")
                path = Path("data/processed/documents.jsonl")
            docs = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            changed = 0
            with runtime.sessions.begin() as db:
                for doc in docs:
                    data = RecipeInput(title=doc["title"], content=doc["content"], source=doc["source"],
                                       source_type=doc["source_type"], provenance=doc,
                                       ingredients=ingredients_from_text(doc.get("sections", {}).get("ingredients", "")))
                    _, updated = save(db, data, doc["document_id"])
                    changed += int(updated)
                job = db.get(ImportJob, job_id)
                job.status, job.result = "completed", {"loaded": len(docs), "changed": changed, "errors": 0}
            runtime.logger.info("Импорт | загружено: %d | изменено: %d | ошибок: 0", len(docs), changed)
        except Exception as error:
            log_error(runtime.logger, "Импорт", error)
            with runtime.sessions.begin() as db:
                job = db.get(ImportJob, job_id)
                job.status, job.result = "failed", {"errors": 1, "reason": type(error).__name__}

    async def import_worker():
        # A worker restart safely retries unfinished imports; stable document IDs prevent duplicates.
        with runtime.sessions.begin() as db:
            for job in db.scalars(select(ImportJob).where(ImportJob.status == "running")):
                job.status = "queued"
            if os.environ.get("AUTO_IMPORT_SEED", "false").lower() == "true":
                if not db.scalar(select(Recipe.id).limit(1)) and not db.scalar(select(ImportJob.id).where(ImportJob.status == "queued").limit(1)):
                    db.add(ImportJob(id=str(uuid4()), source="seed", status="queued"))
        while True:
            job_id = None
            with runtime.sessions.begin() as db:
                job = db.scalar(select(ImportJob).where(ImportJob.status == "queued").order_by(ImportJob.created_at).limit(1))
                if job:
                    job.status, job_id = "running", job.id
            if job_id:
                await asyncio.to_thread(process_import, job_id)
            await asyncio.sleep(0.5)

    if workers:
        runtime.hooks.append(import_worker)
    app.state.save_recipe = save
    app.state.process_import = process_import
    return app


app = create_app()
