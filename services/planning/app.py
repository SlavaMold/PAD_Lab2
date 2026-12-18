import os
from uuid import uuid4

from fastapi import Depends, HTTPException
from sqlalchemy import Column, Integer, JSON, String, select
from sqlalchemy.orm import declarative_base

from shared.contracts import PlanInput
from shared.runtime import Runtime, remote_json, service_app
from shared.security import authenticated

Base = declarative_base()


class Plan(Base):
    __tablename__ = "plans"
    id = Column(String(36), primary_key=True)
    owner_id = Column(String(36), nullable=False, index=True)
    entries = Column(JSON, nullable=False)
    version = Column(Integer, nullable=False)


def create_app(database_url=None, messaging=None, recipe_client=None):
    runtime = Runtime("planning", Base.metadata, database_url, messaging)
    app = service_app(runtime)
    lookup = recipe_client or (lambda rid: remote_json(os.environ.get("RECIPES_URL", "http://127.0.0.1:8102") + "/internal/recipes/" + rid))

    def own(db, pid, actor):
        row = db.get(Plan, pid, with_for_update=True)
        if not row or row.owner_id != actor["sub"]:
            raise HTTPException(404, "План не найден")
        return row

    def expand(data):
        cache = {}
        entries = []
        for entry in data.entries:
            if entry.recipe_id not in cache:
                cache[entry.recipe_id] = lookup(entry.recipe_id)
            recipe = cache[entry.recipe_id]
            entries.append({**entry.model_dump(mode="json"), "recipe_title": recipe["title"],
                            "recipe_version": recipe["version"], "base_servings": recipe["servings"],
                            "ingredients": recipe["ingredients"]})
        return entries

    def view(row):
        return {"id": row.id, "entries": row.entries, "version": row.version}

    def emit(db, row, deleted=False):
        runtime.emit(db, "MealPlanUpdated", {**view(row), "owner_id": row.owner_id, "deleted": deleted})

    @app.get("/plans")
    def listing(actor=Depends(authenticated)):
        with runtime.sessions() as db:
            return [view(row) for row in db.scalars(select(Plan).where(Plan.owner_id == actor["sub"]))]

    @app.post("/plans", status_code=201)
    def create(data: PlanInput, actor=Depends(authenticated)):
        entries = expand(data)
        with runtime.sessions.begin() as db:
            row = Plan(id=str(uuid4()), owner_id=actor["sub"], entries=entries, version=1)
            db.add(row)
            db.flush()
            emit(db, row)
            return view(row)

    @app.put("/plans/{pid}")
    def update(pid: str, data: PlanInput, actor=Depends(authenticated)):
        with runtime.sessions() as db:
            own(db, pid, actor)
        entries = expand(data)
        with runtime.sessions.begin() as db:
            row = own(db, pid, actor)
            row.entries, row.version = entries, row.version + 1
            emit(db, row)
            return view(row)

    @app.delete("/plans/{pid}", status_code=204)
    def delete(pid: str, actor=Depends(authenticated)):
        with runtime.sessions.begin() as db:
            row = own(db, pid, actor)
            row.version += 1
            row.entries = []
            emit(db, row, deleted=True)
            db.delete(row)

    return app


app = create_app()
