"""Real HTTP integration scenario; no mocked services, DB or broker."""
import argparse
import json
import secrets
import sys
import time
from pathlib import Path

import httpx
from dotenv import dotenv_values


def run(base_url="http://127.0.0.1:8088", rag=False):
    root = Path(__file__).resolve().parents[1]
    env = dotenv_values(root / ".env")
    checks = []
    client = httpx.Client(base_url=base_url, timeout=15, trust_env=False)

    def request(method, path, body=None, expected=200):
        response = client.request(method, "/api"+path, json=body)
        if response.status_code != expected:
            raise AssertionError(f"{method} {path}: expected {expected}, got {response.status_code}")
        return response.json() if response.content else None

    def check(label, condition):
        if not condition:
            raise AssertionError(label)
        checks.append({"check": label, "passed": True})
        print("OK | " + label)

    try:
        request("GET", "/recipes", expected=401)
        check("Unauthorized access rejected", True)
        admin = request("POST", "/auth/login", {"email": env["BOOTSTRAP_ADMIN_EMAIL"], "password": env["BOOTSTRAP_ADMIN_PASSWORD"]})
        client.headers["Authorization"] = "Bearer " + admin["access_token"]
        job = request("POST", "/imports", {"source": "seed"}, 202)
        for _ in range(120):
            state = request("GET", "/imports/"+job["id"])
            if state["status"] in {"completed", "failed"}:
                break
            time.sleep(0.5)
        check("Seed import completed with provenance", state["status"] == "completed" and state["result"]["loaded"] > 0)
        body = {"title": "Integration chicken", "content": "Cook 400 g of chicken. Serve with rice. This recipe serves two.",
                "servings": 2, "ingredients": [{"name": "Chicken", "quantity": "400", "unit": "g"}]}
        rec = request("POST", "/recipes", body, 201)
        email, password = "smoke-"+secrets.token_hex(6)+"@example.org", secrets.token_urlsafe(18)
        request("POST", "/auth/register", {"email": email, "password": password, "name": "Smoke user"}, 201)
        login = request("POST", "/auth/login", {"email": email, "password": password})
        client.headers["Authorization"] = "Bearer " + login["access_token"]
        request("POST", "/recipes", body, 403)
        check("User cannot edit shared catalogue", True)
        collection = request("POST", "/collections", {"name": "Smoke favourites"}, 201)
        updated = request("PUT", f"/collections/{collection['id']}/recipes/{rec['id']}")
        check("Collection references recipe via service API", rec["id"] in updated["recipes"])
        plan = request("POST", "/plans", {"entries": [{"date": "2026-12-10", "meal": "dinner", "recipe_id": rec["id"], "servings": 4}]}, 201)
        for _ in range(60):
            lists = request("GET", "/shopping-lists")
            found = next((row for row in lists if row["id"] == plan["id"]), None)
            if found:
                break
            time.sleep(0.5)
        check("RabbitMQ delivered meal plan and shopping scaled portions", found is not None and float(found["items"][0]["quantity"]) == 800)
        item = found["items"][0]
        updated = request("PATCH", f"/shopping-lists/{plan['id']}/items/{item['id']}", {"checked": True})
        check("Purchase check persisted", updated["items"][0]["checked"])
        if rag:
            for _ in range(1200):
                state = request("GET", "/assistant/status")
                if state["index_status"] == "ready" and state["synchronized"]:
                    break
                if state["index_status"] == "error":
                    raise AssertionError("RAG indexing error: " + str(state["index_error"]))
                time.sleep(1)
            check("Real BGE/Qdrant index ready", state["index_status"] == "ready" and state["synchronized"])
            query = request("POST", "/assistant/queries", {"query": "Сколько говядины нужно для белой фасоли с мясом?", "context_k": 1}, 202)
            for _ in range(1200):
                state = request("GET", "/assistant/queries/"+query["id"])
                if state["status"] in {"completed", "failed"}:
                    break
                time.sleep(1)
            check("Real Qwen answer grounded in sources", state["status"] == "completed" and "700" in state["result"]["answer"] and bool(state["result"]["sources"]))
            request("DELETE", "/assistant/queries/"+query["id"], expected=204)
        else:
            state = request("GET", "/assistant/status")
            check("Assistant exposes explicit mode", state["mode"] in {"disabled", "rag"})
        client.headers["Authorization"] = "Bearer " + admin["access_token"]
        request("GET", "/collections")
        request("DELETE", "/collections/"+collection["id"], expected=404)
        check("Cross-user access rejected", True)
        request("DELETE", "/recipes/"+rec["id"], expected=204)
        return {"kind": "real_http_integration", "rag": rag, "checks": checks, "passed": len(checks), "errors": 0}
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8088")
    parser.add_argument("--rag", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        report = run(args.base_url, args.rag)
        code = 0
    except Exception as error:
        report, code = {"kind": "real_http_integration", "errors": 1, "reason": str(error)[:200]}, 1
        print("ERROR | " + report["reason"])
    output = root / "data/verification" / ("smoke_rag.json" if args.rag else "smoke_core.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    raise SystemExit(code)
