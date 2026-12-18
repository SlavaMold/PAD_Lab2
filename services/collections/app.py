import os
from uuid import uuid4

from fastapi import Depends, HTTPException
from pydantic import Field
from sqlalchemy import Column, JSON, String, select
from sqlalchemy.orm import declarative_base

from shared.contracts import Contract
from shared.runtime import Runtime, remote_json, service_app
from shared.security import authenticated

Base = declarative_base()


class Collection(Base):
    __tablename__ = "collections"
    id = Column(String(36), primary_key=True)
    owner_id = Column(String(36), nullable=False, index=True)
    name = Column(String(100), nullable=False)
    recipes = Column(JSON, nullable=False)


class CollectionInput(Contract):
    name: str = Field(min_length=1, max_length=100)


def create_app(database_url=None, messaging=None, recipe_client=None):
    runtime = Runtime("collections", Base.metadata, database_url, messaging)
    app = service_app(runtime)
    lookup = recipe_client or (lambda rid: remote_json(os.environ.get("RECIPES_URL", "http://127.0.0.1:8102") + "/internal/recipes/" + rid))

    def own(db, cid, actor):
        row = db.get(Collection, cid, with_for_update=True)
        if not row or row.owner_id != actor["sub"]:
            raise HTTPException(404, "Подборка не найдена")
        return row

    def view(row):
        return {"id": row.id, "name": row.name, "recipes": row.recipes}

    @app.get("/collections")
    def listing(actor=Depends(authenticated)):
        with runtime.sessions() as db:
            return [view(row) for row in db.scalars(select(Collection).where(Collection.owner_id == actor["sub"]))]

    @app.post("/collections", status_code=201)
    def create(data: CollectionInput, actor=Depends(authenticated)):
        with runtime.sessions.begin() as db:
            row = Collection(id=str(uuid4()), owner_id=actor["sub"], name=data.name, recipes=[])
            db.add(row)
            return view(row)

    @app.put("/collections/{cid}/recipes/{rid}")
    def add(cid: str, rid: str, actor=Depends(authenticated)):
        with runtime.sessions.begin() as db:
            row = own(db, cid, actor)
            lookup(rid)
            row.recipes = list(dict.fromkeys([*row.recipes, rid]))
            return view(row)

    @app.delete("/collections/{cid}/recipes/{rid}")
    def remove(cid: str, rid: str, actor=Depends(authenticated)):
        with runtime.sessions.begin() as db:
            row = own(db, cid, actor)
            row.recipes = [item for item in row.recipes if item != rid]
            return view(row)

    @app.delete("/collections/{cid}", status_code=204)
    def delete(cid: str, actor=Depends(authenticated)):
        with runtime.sessions.begin() as db:
            db.delete(own(db, cid, actor))

    return app


app = create_app()
