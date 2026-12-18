"""Prove durable event delivery while shopping consumer is stopped. Always restart it."""
import json
import secrets
import subprocess
import time
from pathlib import Path

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


def compose(*args):
    subprocess.run(["docker", "compose", "-p", "cooking-lab2", "-f", str(ROOT / "compose.yaml"), *args],
                   cwd=ROOT, check=True, capture_output=True)


def main():
    env = dotenv_values(ROOT / ".env")
    base = "http://127.0.0.1:" + env.get("GATEWAY_PORT", "8088")
    with httpx.Client(base_url=base, timeout=15, trust_env=False) as client:
        def api(method, path, payload=None):
            result = client.request(method, "/api"+path, json=payload)
            result.raise_for_status()
            return result.json() if result.content else None

        login = api("POST", "/auth/login", {"email": env["BOOTSTRAP_ADMIN_EMAIL"], "password": env["BOOTSTRAP_ADMIN_PASSWORD"]})
        client.headers["Authorization"] = "Bearer " + login["access_token"]
        recipe = api("POST", "/recipes", {"title": "Resilience rice", "content": "Boil 100 g rice in water until cooked. This is one serving.",
                                          "servings": 1, "ingredients": [{"name": "Rice", "quantity": "100", "unit": "g"}]})
        try:
            compose("stop", "shopping")
            plan = api("POST", "/plans", {"entries": [{"date": "2026-12-10", "meal": "lunch", "recipe_id": recipe["id"], "servings": 3}]})
            time.sleep(3)
            compose("start", "shopping")
            for _ in range(120):
                try:
                    lists = api("GET", "/shopping-lists")
                    found = next((row for row in lists if row["id"] == plan["id"]), None)
                    if found:
                        assert float(found["items"][0]["quantity"]) == 300
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.5)
            else:
                raise AssertionError("Event was not delivered after shopping restart")
            api("DELETE", "/plans/"+plan["id"])
            print("OK | Consumer stopped -> plan saved -> consumer restarted -> purchases recovered")
            output = ROOT / "data/verification/resilience.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({"kind": "real_broker_outage", "checks": 1, "errors": 0,
                                          "expected_quantity": 300, "observed_quantity": 300}, indent=2), encoding="utf-8")
        finally:
            compose("start", "shopping")
            api("DELETE", "/recipes/"+recipe["id"])


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("ERROR | " + type(error).__name__)
        raise SystemExit(1)
