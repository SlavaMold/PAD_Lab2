import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.clear_my_system import ResetStep, prepare_data, run


class ResetTests(unittest.TestCase):
    def test_langfuse_ledger_factory_reads_without_remote_mutation(self):
        import hashlib
        import json
        from src.clear_my_system import prepare_langfuse
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data/observability").mkdir(parents=True)
            base, public = "https://cloud.langfuse.com", "test-public-key"
            (root / ".env").write_text(f"LANGFUSE_ENABLED=true\nLANGFUSE_BASE_URL={base}\nLANGFUSE_PUBLIC_KEY={public}\nLANGFUSE_SECRET_KEY=test-secret-key\n", encoding="utf-8")
            rows = [{"trace_id": "a" * 32, "base_url": base, "project_key": hashlib.sha256((base + "\0" + public).encode()).hexdigest()}]
            path = root / "data/observability/traces.json"
            path.write_text(json.dumps(rows), encoding="utf-8")
            with patch("requests.Session") as remote:
                step = prepare_langfuse(root)
                self.assertEqual(step.records, 1)
                remote.assert_not_called()
                self.assertEqual(json.loads(path.read_text()), rows)

    def test_data_plan_read_only_and_input_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data/input_docs").mkdir(parents=True)
            original = root / "data/input_docs/user.docx"
            original.write_bytes(b"source")
            generated = root / "data/verification/smoke.json"
            generated.parent.mkdir()
            generated.write_text("{}")
            step = prepare_data(root)
            self.assertTrue(generated.exists())
            step.reset()
            self.assertEqual(original.read_bytes(), b"source")
            self.assertFalse(generated.exists())

    def test_dry_run_calls_no_mutation(self):
        effects = []
        with patch("src.clear_my_system.RESET_HANDLERS", (lambda root: ResetStep("fake", lambda: effects.append("reset")),)), patch("src.clear_my_system.docker") as docker:
            result = run(dry_run=True)
            self.assertTrue(result["dry_run"])
            docker.assert_not_called()
            self.assertEqual(effects, [])

    def test_preflight_failure_stops_before_reset(self):
        effects = []
        def invalid(root):
            raise ValueError("preflight")
        with patch("src.clear_my_system.RESET_HANDLERS", (lambda root: ResetStep("fake", lambda: effects.append("reset")), invalid)):
            with self.assertRaises(ValueError):
                run()
        self.assertEqual(effects, [])
