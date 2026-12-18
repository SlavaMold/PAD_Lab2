import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from services.identity.app import create_app as identity_app
from services.recipes.app import create_app as recipes_app, ImportJob
from shared.security import issue_token
from types import SimpleNamespace
from sqlalchemy import select


class PlatformTests(unittest.TestCase):
    def test_bootstrap_does_not_reset_existing_admin_password(self):
        with tempfile.TemporaryDirectory() as folder:
            url = "sqlite:///" + str(Path(folder) / "users.db")
            env = {"BOOTSTRAP_ON_START": "true", "BOOTSTRAP_ADMIN_EMAIL": "admin@example.org", "BOOTSTRAP_ADMIN_PASSWORD": "InitialPassword42"}
            with patch.dict(os.environ, env), TestClient(identity_app(url, False)) as client:
                response = client.post("/auth/login", json={"email": env["BOOTSTRAP_ADMIN_EMAIL"], "password": env["BOOTSTRAP_ADMIN_PASSWORD"]})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["user"]["role"], "admin")
            env["BOOTSTRAP_ADMIN_PASSWORD"] = "DifferentPassword42"
            with patch.dict(os.environ, env), TestClient(identity_app(url, False)) as client:
                self.assertEqual(client.post("/auth/login", json={"email": env["BOOTSTRAP_ADMIN_EMAIL"], "password": "InitialPassword42"}).status_code, 200)

    def test_automatic_seed_is_not_repeated_after_restart(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"AUTO_IMPORT_SEED": "true"}):
            url = "sqlite:///" + str(Path(folder) / "recipes.db")
            header = {"Authorization": "Bearer " + issue_token(SimpleNamespace(id="test", role="admin"))}
            for _ in range(2):
                app = recipes_app(url, False)
                with TestClient(app) as client:
                    for attempt in range(80):
                        recipes = client.get("/recipes", headers=header).json()
                        if recipes:
                            break
                        time.sleep(0.05)
                    self.assertGreaterEqual(len(recipes), 30)
                    with app.state.runtime.sessions() as db:
                        self.assertEqual(len(list(db.scalars(select(ImportJob)))), 1)

    def test_response_exposes_actual_pod_instance(self):
        with patch.dict(os.environ, {"POD_NAME": "collections-demo-pod"}), TestClient(identity_app("sqlite://", False)) as client:
            self.assertEqual(client.get("/health").json()["instance"], "collections-demo-pod")
            self.assertEqual(client.get("/health").headers["x-service-instance"], "collections-demo-pod")
