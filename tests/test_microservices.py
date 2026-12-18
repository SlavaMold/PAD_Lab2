import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

os.environ.setdefault("JWT_SECRET", "test-jwt-secret-" * 4)
os.environ.setdefault("INTERNAL_SERVICE_KEY", "test-internal-key-" * 4)
os.environ["MESSAGING_ENABLED"] = "false"

import httpx
import jwt
from fastapi.testclient import TestClient
from sqlalchemy import select

from shared.security import issue_token, password_hash, password_matches
from shared.contracts import ingredients_from_text
from services.identity.app import create_app as identity_app
from services.recipes.app import Recipe, create_app as recipes_app
from services.collections.app import create_app as collections_app
from services.planning.app import create_app as planning_app
from services.shopping.app import ShoppingList, aggregate, create_app as shopping_app
from services.assistant.app import IndexState, RecipeReplica, create_app as assistant_app
from gateway.app import create_app as gateway_app


def auth(uid="user-one", role="user"):
    return {"Authorization": "Bearer " + issue_token(SimpleNamespace(id=uid, role=role))}


def recipe():
    return {"id": "recipe-1", "title": "Курица с рисом", "content": "Курица 400 г. Отварить рис и приготовить курицу.",
            "servings": 2, "version": 1, "source": "manual", "source_type": "manual", "provenance": {},
            "ingredients": [{"name": "Курица", "quantity": "400", "unit": "г", "original": "Курица — 400 г"}], "deleted": False}


def event(kind, payload, eid=None):
    return {"id": eid or str(uuid4()), "type": kind, "schema_version": 1, "payload": payload, "request_id": "test-request"}


class IdentityTests(unittest.TestCase):
    def test_registration_login_and_profile_do_not_leak_hash(self):
        with TestClient(identity_app("sqlite://", False)) as client:
            body = {"email": "one@example.org", "password": "StrongPassword42", "name": "One"}
            result = client.post("/auth/register", json=body)
            self.assertEqual(result.status_code, 201)
            self.assertNotIn("password", result.json())
            self.assertEqual(result.json()["role"], "user")
            self.assertEqual(client.post("/auth/register", json=body).status_code, 409)
            credentials = {k: body[k] for k in ("email", "password")}
            login = client.post("/auth/login", json=credentials)
            self.assertEqual(login.status_code, 200)
            headers = {"Authorization": "Bearer " + login.json()["access_token"]}
            self.assertEqual(client.patch("/users/me", json={"name": "New"}, headers=headers).json()["name"], "New")
            self.assertEqual(client.get("/users/me", headers=headers).json()["name"], "New")
            credentials["password"] = "WrongPassword42"
            self.assertEqual(client.post("/auth/login", json=credentials).status_code, 401)

    def test_role_injection_expired_and_tampered_tokens(self):
        with TestClient(identity_app("sqlite://", False)) as client:
            self.assertEqual(client.post("/auth/register", json={"email": "x@a.org", "password": "StrongPassword42", "name": "x", "role": "admin"}).status_code, 422)
            self.assertEqual(client.get("/users/me").status_code, 401)
            expired = jwt.encode({"sub": "x", "role": "admin", "exp": time.time()-10, "iat": time.time()-100,
                                  "iss": "lab2-identity", "aud": "lab2-services"}, os.environ["JWT_SECRET"], algorithm="HS256")
            self.assertEqual(client.get("/users/me", headers={"Authorization": "Bearer " + expired}).status_code, 401)
            self.assertEqual(client.get("/users/me", headers={"Authorization": "Bearer forged"}).status_code, 401)

    def test_password_salts_and_verification(self):
        a, b = password_hash("StrongPassword42"), password_hash("StrongPassword42")
        self.assertNotEqual(a, b)
        self.assertTrue(password_matches("StrongPassword42", a))
        self.assertFalse(password_matches("different", a))


class RecipeTests(unittest.TestCase):
    def test_admin_crud_versions_and_transactional_events(self):
        app = recipes_app("sqlite://", False, workers=False)
        with TestClient(app) as client:
            body = {k: v for k, v in recipe().items() if k not in {"id", "version", "deleted"}}
            self.assertEqual(client.post("/recipes", json=body, headers=auth()).status_code, 403)
            response = client.post("/recipes", json=body, headers=auth(role="admin"))
            self.assertEqual(response.status_code, 201)
            rid = response.json()["id"]
            same = client.put("/recipes/"+rid, json=body, headers=auth(role="admin"))
            self.assertEqual(same.json()["version"], 1)
            body["provenance"] = {"fetched_at": "new fetch timestamp"}
            same = client.put("/recipes/"+rid, json=body, headers=auth(role="admin"))
            self.assertEqual(same.json()["version"], 1)
            self.assertEqual(same.json()["provenance"], body["provenance"])
            body["title"] = "Изменённый рецепт"
            updated = client.put("/recipes/"+rid, json=body, headers=auth(role="admin"))
            self.assertEqual(updated.json()["version"], 2)
            self.assertEqual(client.get("/internal/recipes/"+rid).status_code, 401)
            self.assertEqual(client.get("/internal/recipes/"+rid, headers={"X-Service-Key": os.environ["INTERNAL_SERVICE_KEY"]}).status_code, 200)
            client.delete("/recipes/"+rid, headers=auth(role="admin"))
            self.assertEqual(client.get("/recipes/"+rid, headers=auth()).status_code, 404)
            with app.state.runtime.sessions() as db:
                rows = list(db.execute(select(app.state.runtime.outbox)))
                self.assertEqual(len(rows), 3)
                self.assertEqual(rows[-1].body["type"], "RecipeDeleted")

    def test_import_is_idempotent_and_keeps_provenance(self):
        app = recipes_app("sqlite://", False, workers=False)
        with TestClient(app) as client:
            for repeat in range(2):
                jid = client.post("/imports", json={"source": "seed"}, headers=auth(role="admin")).json()["id"]
                app.state.process_import(jid)
                result = client.get("/imports/"+jid, headers=auth(role="admin")).json()
                self.assertEqual(result["status"], "completed")
                self.assertGreater(result["result"]["loaded"], 0)
                if repeat:
                    self.assertEqual(result["result"]["changed"], 0)
            rows = client.get("/recipes", headers=auth()).json()
            self.assertTrue(rows[0]["provenance"].get("raw_path"))

    def test_transaction_rollback_leaves_no_event(self):
        app = recipes_app("sqlite://", False, workers=False)
        with TestClient(app):
            with self.assertRaises(RuntimeError):
                with app.state.runtime.sessions.begin() as db:
                    app.state.runtime.emit(db, "RecipeUpdated", recipe())
                    raise RuntimeError("rollback")
            self.assertEqual(app.state.runtime.pending(), [])


class BusinessTests(unittest.TestCase):
    def test_collections_are_private_and_add_is_idempotent(self):
        app = collections_app("sqlite://", False, recipe_client=lambda rid: recipe())
        with TestClient(app) as client:
            cid = client.post("/collections", json={"name": "Избранное"}, headers=auth()).json()["id"]
            self.assertEqual(client.put(f"/collections/{cid}/recipes/recipe-1", headers=auth("other")).status_code, 404)
            for _ in range(2):
                result = client.put(f"/collections/{cid}/recipes/recipe-1", headers=auth())
                self.assertEqual(result.json()["recipes"], ["recipe-1"])
            self.assertEqual(client.get("/collections", headers=auth("other")).json(), [])

    def test_plan_event_shopping_scaling_duplicates_and_stale_delivery(self):
        plans = planning_app("sqlite://", False, recipe_client=lambda rid: recipe())
        shopping = shopping_app("sqlite://", False)
        with TestClient(plans) as pc, TestClient(shopping) as sc:
            entry = {"date": "2026-12-10", "meal": "dinner", "recipe_id": "recipe-1", "servings": 4}
            created = pc.post("/plans", json={"entries": [entry]}, headers=auth())
            self.assertEqual(created.status_code, 201)
            pid = created.json()["id"]
            self.assertEqual(pc.delete("/plans/"+pid, headers=auth("other")).status_code, 404)
            rt = shopping.state.runtime
            first = plans.state.runtime.pending()[0]["body"]
            self.assertTrue(rt.consume(first))
            self.assertFalse(rt.consume(first))
            result = sc.get("/shopping-lists", headers=auth()).json()[0]
            self.assertEqual(DecimalValue(result["items"][0]["quantity"]), 800)
            self.assertEqual(sc.get("/shopping-lists", headers=auth("other")).json(), [])
            itemid = result["items"][0]["id"]
            self.assertEqual(sc.patch(f"/shopping-lists/{pid}/items/{itemid}", json={"checked": True}, headers=auth("other")).status_code, 404)
            sc.patch(f"/shopping-lists/{pid}/items/{itemid}", json={"checked": True}, headers=auth())
            entry["servings"] = 2
            pc.put("/plans/"+pid, json={"entries": [entry]}, headers=auth())
            second = plans.state.runtime.pending()[1]["body"]
            rt.consume(second)
            # A different envelope with an old aggregate version is harmless too.
            first["id"] = str(uuid4())
            rt.consume(first)
            result = sc.get("/shopping-lists", headers=auth()).json()[0]
            self.assertEqual(result["version"], 2)
            self.assertEqual(DecimalValue(result["items"][0]["quantity"]), 400)
            self.assertFalse(result["items"][0]["checked"])
            pc.delete("/plans/"+pid, headers=auth())
            rt.consume(plans.state.runtime.pending()[2]["body"])
            self.assertEqual(sc.get("/shopping-lists", headers=auth()).json(), [])

    def test_unknown_measures_preserved_and_units_not_converted(self):
        items = ingredients_from_text("Мясо — 700 г\nСоль — по вкусу\nФасоль — 1.5 ст. (200 мл) белая")
        self.assertEqual(items[0]["quantity"], "700")
        self.assertIsNone(items[2]["quantity"])
        self.assertIn("200 мл", items[2]["original"])
        entries = [{"servings": 1, "base_servings": 1, "recipe_title": "Test", "ingredients": [
            {"name": "Мука", "quantity": "100", "unit": "г"}, {"name": "Мука", "quantity": "1", "unit": "кг"}]}]
        self.assertEqual(len(aggregate(entries)), 2)

    def test_failed_event_rolls_back_inbox_and_state(self):
        app = shopping_app("sqlite://", False)
        with TestClient(app):
            bad = event("MealPlanUpdated", {"id": "bad"})
            with self.assertRaises(KeyError):
                app.state.runtime.consume(bad)
            with app.state.runtime.sessions() as db:
                self.assertIsNone(db.execute(select(app.state.runtime.inbox)).first())
                self.assertEqual(list(db.scalars(select(ShoppingList))), [])


def DecimalValue(value):
    from decimal import Decimal
    return Decimal(value)


class AssistantTests(unittest.TestCase):
    def test_recipe_events_reconcile_versions_and_reject_unready_requests(self):
        app = assistant_app("sqlite://", False, workers=False, mode="rag")
        with TestClient(app) as client:
            rt = app.state.runtime
            rt.consume(event("RecipeUpdated", recipe()))
            newer = {**recipe(), "version": 2, "deleted": True}
            rt.consume(event("RecipeDeleted", newer))
            rt.consume(event("RecipeUpdated", recipe()))
            with rt.sessions() as db:
                self.assertTrue(db.get(RecipeReplica, "recipe-1").deleted)
                self.assertEqual(db.get(IndexState, 1).revision, 2)
            self.assertEqual(client.post("/assistant/queries", json={"query": "Как приготовить курицу?"}, headers=auth()).status_code, 503)

    def test_jobs_have_ownership_cleanup_and_real_adapter_boundary(self):
        class Adapter:
            def answer(self, query, k, rid):
                return {"answer": "unit test adapter", "sources": [], "status": "answered"}
        app = assistant_app("sqlite://", False, workers=False, mode="rag", adapter_factory=Adapter)
        with TestClient(app) as client:
            with app.state.runtime.sessions.begin() as db:
                db.add(IndexState(id=1, revision=1, indexed_revision=1))
            app.state.index_status = "ready"
            response = client.post("/assistant/queries", json={"query": "Как приготовить курицу?", "context_k": 3}, headers=auth())
            self.assertEqual(response.status_code, 202)
            jid = response.json()["id"]
            self.assertEqual(client.get("/assistant/queries/"+jid, headers=auth("other")).status_code, 404)
            app.state.run_answer(jid)
            self.assertEqual(client.get("/assistant/queries/"+jid, headers=auth()).json()["status"], "completed")
            client.delete("/assistant/queries/"+jid, headers=auth())
            self.assertEqual(client.get("/assistant/queries/"+jid, headers=auth()).status_code, 404)

    def test_disabled_mode_returns_explicit_error(self):
        with TestClient(assistant_app("sqlite://", False, workers=False, mode="disabled")) as client:
            response = client.post("/assistant/queries", json={"query": "Как готовить?"}, headers=auth())
            self.assertEqual(response.status_code, 503)
            self.assertIn("выключен", response.json()["error"])


class GatewayTests(unittest.TestCase):
    def test_routes_request_id_no_internal_key_forwarding_and_docs(self):
        calls = []
        def respond(request):
            calls.append(request)
            if request.url.path == "/openapi.json":
                return httpx.Response(200, json={"paths": {"/recipes": {}, "/internal/recipes": {}}})
            return httpx.Response(200, json={"ok": True})
        with TestClient(gateway_app(httpx.MockTransport(respond))) as client:
            result = client.get("/api/recipes", headers={**auth(), "X-Service-Key": "forged", "X-Request-ID": "request-test-123"})
            self.assertEqual(result.headers["x-request-id"], "request-test-123")
            self.assertNotIn("x-service-key", calls[-1].headers)
            self.assertEqual(client.get("/api/internal/recipes").status_code, 404)
            self.assertEqual(client.post("/api/recipes", headers={"Origin": "https://foreign.invalid"}).status_code, 403)
            schema = client.get("/service-docs/recipes/openapi.json").json()
            self.assertNotIn("/internal/recipes", schema["paths"])

    def test_upstream_timeout_is_safe(self):
        def timeout(request):
            raise httpx.ReadTimeout("secret upstream error")
        with TestClient(gateway_app(httpx.MockTransport(timeout))) as client:
            result = client.get("/api/recipes")
            self.assertEqual(result.status_code, 504)
            self.assertNotIn("secret", result.text)


if __name__ == "__main__":
    unittest.main()
