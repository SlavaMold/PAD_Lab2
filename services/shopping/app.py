import hashlib
from decimal import Decimal

from fastapi import Depends, HTTPException
from sqlalchemy import Boolean, Column, Integer, JSON, String, select
from sqlalchemy.orm import declarative_base

from shared.contracts import Contract
from shared.runtime import Runtime, service_app
from shared.security import authenticated

Base = declarative_base()


class ShoppingList(Base):
    __tablename__ = "shopping_lists"
    id = Column(String(36), primary_key=True)
    owner_id = Column(String(36), nullable=False, index=True)
    version = Column(Integer, nullable=False)
    items = Column(JSON, nullable=False)
    deleted = Column(Boolean, nullable=False, default=False)


class CheckInput(Contract):
    checked: bool


def aggregate(entries, previous=()):
    old = {item["id"]: item for item in previous}
    groups = {}
    for entry in entries:
        factor = Decimal(str(entry["servings"])) / Decimal(str(entry["base_servings"]))
        for ingredient in entry["ingredients"]:
            name = " ".join(ingredient["name"].lower().split())
            unit = ingredient["unit"].lower().strip()
            quantity = ingredient.get("quantity")
            key = (name, unit, quantity is None)
            item = groups.setdefault(key, {"name": ingredient["name"], "unit": unit,
                                          "quantity": Decimal(0) if quantity is not None else None,
                                          "notes": [], "recipe_titles": []})
            if quantity is not None:
                item["quantity"] += Decimal(str(quantity)) * factor
            elif ingredient.get("original") and ingredient["original"] not in item["notes"]:
                item["notes"].append(ingredient["original"])
            if entry["recipe_title"] not in item["recipe_titles"]:
                item["recipe_titles"].append(entry["recipe_title"])
    result = []
    for key, item in sorted(groups.items()):
        item["id"] = hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        item["quantity"] = format(item["quantity"].quantize(Decimal("0.0001")).normalize(), "f") if item["quantity"] is not None else None
        before = old.get(item["id"], {})
        # Changing the required quantity invalidates a previous purchase check.
        item["checked"] = bool(before.get("checked") and before.get("quantity") == item["quantity"])
        result.append(item)
    return result


def create_app(database_url=None, messaging=None):
    runtime = Runtime("shopping", Base.metadata, database_url, messaging)
    app = service_app(runtime)
    runtime.routes = ["MealPlanUpdated"]

    def handle(db, event):
        data = event["payload"]
        row = db.get(ShoppingList, data["id"], with_for_update=True)
        if row and row.version >= data["version"]:
            return
        items = aggregate(data["entries"], row.items if row else [])
        if row:
            row.items, row.version, row.deleted = items, data["version"], data.get("deleted", False)
        else:
            db.add(ShoppingList(id=data["id"], owner_id=data["owner_id"], version=data["version"],
                                items=items, deleted=data.get("deleted", False)))

    runtime.handler = handle

    @app.get("/shopping-lists")
    def listing(actor=Depends(authenticated)):
        with runtime.sessions() as db:
            return [{"id": row.id, "version": row.version, "items": row.items}
                    for row in db.scalars(select(ShoppingList).where(ShoppingList.owner_id == actor["sub"], ShoppingList.deleted.is_(False)))]

    @app.patch("/shopping-lists/{pid}/items/{item_id}")
    def check(pid: str, item_id: str, data: CheckInput, actor=Depends(authenticated)):
        with runtime.sessions.begin() as db:
            row = db.get(ShoppingList, pid, with_for_update=True)
            if not row or row.deleted or row.owner_id != actor["sub"]:
                raise HTTPException(404, "Список не найден")
            items = [dict(item) for item in row.items]
            selected = next((item for item in items if item["id"] == item_id), None)
            if selected is None:
                raise HTTPException(404, "Ингредиент не найден")
            selected["checked"] = data.checked
            row.items = items
            return {"id": row.id, "version": row.version, "items": row.items}

    return app


app = create_app()
