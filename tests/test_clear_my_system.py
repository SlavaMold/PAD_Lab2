import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src import clear_my_system as cleanup


class ClearMySystemTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.generated = {
            "data/raw/doc/recipe.txt": "recipe",
            "data/raw/doc/nested/recipe.json": "{}",
            "data/raw/docx/recipe.txt": "recipe",
            "data/raw/web/recipe.txt": "recipe",
            "data/temp_converted/recipe.docx": "converted",
            "data/processed/documents.jsonl": "{}\n",
            "data/processed/report.json": "{}",
            "data/processed/other.txt": "generated",
            "data/chunked/fixed_size/chars_800/chunks.jsonl": "{}\n",
            "data/embeddings/bge_m3/run_report.json": "{}",
            "data/embeddings/.cache/vector.npy": "cached vector",
            "data/future_stage/database.sqlite": "future data",
            "data/retrieval/retrieval_result.json": "{}",
            "data/retrieval/context.txt": "context",
            "data/evaluation/run/summary.csv": "metrics",
            "data/evaluation/latest.json": "{}",
            "data/generation/run/answer.md": "generated answer",
            "data/generation/run/report.json": "{}",
            "data/generation/latest.json": "{}",
            "data/generation/model_manifest.json": "{}",
            "data/evaluation/grounding/run/report.json": "{}",
            "models/huggingface/weights.bin": "downloaded weights",
            "logs/grabber.log": "old messages",
            "logs/pipeline.log": "old pipeline messages",
        }
        self.preserved = {
            "data/input_docs/original.doc": "original",
            "data/input_docs/nested/original.docx": "original docx",
            "config/sources.yaml": "doc_sources: []",
            "config/generation.yaml": "model: qwen3.5:4b",
            "src/example.py": "# code",
            "tests/example.py": "# tests",
            "Word_Raports/Tasks.docx": "specification",
            "venv/example.txt": "environment",
            ".git/config": "git config",
            ".env": "settings",
            "README.md": "documentation",
            "experiments/retrieval/questions.json": "hand-labelled questions",
        }
        for name, content in {**self.generated, **self.preserved, "registry.json": '{"recipe": {}}'}.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

    def run_cleanup(self, **kwargs):
        with self.assertLogs("rag.purge", level="INFO"):
            return cleanup.run(root=self.root, **kwargs)

    def snapshot(self):
        return {
            path.relative_to(self.root): path.read_bytes()
            for path in self.root.rglob("*") if path.is_file()
        }

    def symlink(self, path, target):
        try:
            path.symlink_to(target, target_is_directory=target.is_dir())
        except OSError as error:
            self.skipTest(f"Создание symlink недоступно: {type(error).__name__}")

    def test_full_reset_preserves_only_input_data_and_project_files(self):
        stats = self.run_cleanup()
        self.assertEqual(stats, {"files": len(self.generated), "records": 1, "errors": 0})
        self.assertEqual(json.loads((self.root / "registry.json").read_text()), {})
        for name, content in self.preserved.items():
            self.assertEqual((self.root / name).read_text(encoding="utf-8"), content, name)
        for name in self.generated:
            self.assertFalse((self.root / name).exists(), name)
        self.assertEqual(list((self.root / "data").iterdir()), [self.root / "data/input_docs"])
        self.assertEqual(list((self.root / "models").iterdir()), [])
        self.assertEqual(list((self.root / "logs").iterdir()), [])

    def test_dry_run_leaves_every_file_and_directory_unchanged(self):
        before = self.snapshot()
        directories = set(self.root.rglob("*"))
        stats = self.run_cleanup(dry_run=True)
        self.assertEqual(before, self.snapshot())
        self.assertEqual(directories, set(self.root.rglob("*")))
        self.assertEqual(stats["files"], len(self.generated))

    def test_repeated_cleanup_is_safe_and_handles_missing_directories(self):
        self.run_cleanup()
        (self.root / "models").rmdir()
        (self.root / "logs").rmdir()
        self.assertEqual(self.run_cleanup(), {"files": 0, "records": 0, "errors": 0})

    def test_ollama_is_stopped_only_during_reset_before_deleting_model_files(self):
        from src.generation import cleanup as ollama
        weights = self.root / "models/ollama/models/blobs/weights"
        weights.parent.mkdir(parents=True)
        weights.write_text("model weights")
        events = []

        def stop(*args):
            self.assertTrue(weights.exists())
            events.append(args)
            return "container-id"

        with patch.object(ollama, "container_ids", return_value=["container-id"]), \
                patch.object(ollama, "inspect_owned", return_value={"State": {"Running": True}}), \
                patch.object(ollama, "docker", side_effect=stop):
            # Планирование и предпросмотр не останавливают сервер и не удаляют кеш.
            (self.root / "compose.yaml").write_text("name: lab1", encoding="utf-8")
            cleanup.prepare_ollama(self.root)
            self.run_cleanup(dry_run=True)
            self.assertFalse(events)
            self.assertTrue(weights.exists())
            self.assertEqual(self.run_cleanup()["errors"], 0)
        self.assertEqual(events, [("stop", "--time", "20", "container-id")])
        self.assertFalse(weights.exists())

    def test_ollama_reset_failure_preserves_local_results(self):
        from src.generation.config import GenerationError
        failing = lambda root: cleanup.ResetStep("Ollama", reset=Mock(side_effect=GenerationError("ошибка остановки")))
        handlers = tuple(failing if item is cleanup.prepare_ollama else item for item in cleanup.RESET_HANDLERS)
        with patch.object(cleanup, "RESET_HANDLERS", handlers):
            before = self.snapshot()
            self.assertEqual(self.run_cleanup()["errors"], 1)
        self.assertEqual(before, self.snapshot())

    def test_ollama_rejects_container_from_another_project_directory(self):
        from src.generation import cleanup as ollama
        from src.generation.config import GenerationError
        row = {"Config": {"Labels": {"com.docker.compose.project": "lab1",
               "com.docker.compose.service": "ollama", "com.docker.compose.project.working_dir": str(self.root.parent)}}}
        with patch.object(ollama, "docker", return_value=json.dumps([row])), self.assertRaises(GenerationError):
            ollama.inspect_owned("container-id", self.root)

    def test_corrupt_or_missing_registry_can_be_reset(self):
        path = self.root / "registry.json"
        path.write_text("broken", encoding="utf-8")
        self.assertEqual(self.run_cleanup()["errors"], 0)
        self.assertEqual(path.read_text().strip(), "{}")
        path.unlink()
        self.assertEqual(self.run_cleanup()["errors"], 0)
        self.assertEqual(path.read_text().strip(), "{}")

    def test_rejects_outside_root_and_input_docs(self):
        for path in (self.root.parent / "outside", self.root, self.root / "data/input_docs",
                     self.root / "data/input_docs/nested/original.docx"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                cleanup.checked_path(path, self.root)

    def test_invalid_registry_aborts_before_any_deletion(self):
        path = self.root / "registry.json"
        path.unlink()
        path.mkdir()
        before = self.snapshot()
        with self.assertRaises(ValueError):
            cleanup.run(root=self.root)
        self.assertEqual(before, self.snapshot())

    def test_unreadable_directory_aborts_before_any_deletion(self):
        before = self.snapshot()
        original = Path.iterdir
        blocked = self.root / "data/embeddings"

        def iterdir(path):
            if path == blocked:
                raise PermissionError(13, "denied", str(blocked))
            return original(path)

        with patch.object(Path, "iterdir", iterdir), self.assertRaises(PermissionError):
            cleanup.run(root=self.root)
        self.assertEqual(before, self.snapshot())

    def test_cli_supports_module_and_direct_launch_from_root_or_src(self):
        # Отдельная копия CLI: даже полноценный запуск удаляет только fixtures.
        for name in ("clear_my_system.py", "common/__init__.py", "common/logging.py",
                     "common/paths.py", "common/storage.py"):
            destination = self.root / "src" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cleanup.PROJECT_ROOT / "src" / name, destination)
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        before = {path: content for path, content in self.snapshot().items()
                  if path.parts[0] in {"data", "models"} or str(path) == "registry.json"}
        for command, working in ((["-m", "src.clear_my_system"], self.root),
                                 (["clear_my_system.py"], self.root / "src"),
                                 (["src/clear_my_system.py"], self.root)):
            with self.subTest(command=command):
                result = subprocess.run(
                    [sys.executable, *command, "--dry-run"], cwd=working, env=environment,
                    capture_output=True, text=True, encoding="utf-8", timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("Предпросмотр", result.stdout)
                after = {path: content for path, content in self.snapshot().items() if path in before}
                self.assertEqual(before, after)
        result = subprocess.run(
            [sys.executable, "clear_my_system.py"], cwd=self.root / "src", env=environment,
            capture_output=True, text=True, encoding="utf-8", timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(list((self.root / "data").iterdir()), [self.root / "data/input_docs"])
        self.assertNotIn("old pipeline messages", (self.root / "logs/pipeline.log").read_text(encoding="utf-8"))

    def test_symlinks_are_unlinked_without_deleting_their_targets(self):
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        target = Path(outside.name) / "keep.txt"
        target.write_text("outside", encoding="utf-8")
        link = self.root / "models/huggingface/weights_link.bin"
        directory_link = self.root / "data/raw/linked_directory"
        dangling = self.root / "models/huggingface/dangling"
        self.symlink(link, target)
        self.symlink(directory_link, target.parent)
        self.symlink(dangling, target.parent / "missing")
        stats = self.run_cleanup()
        self.assertEqual(stats["errors"], 0)
        self.assertEqual(stats["files"], len(self.generated) + 3)
        self.assertEqual(target.read_text(), "outside")
        self.assertFalse(link.is_symlink())
        self.assertFalse(directory_link.is_symlink())
        self.assertFalse(dangling.is_symlink())

    def test_symlink_directory_root_cannot_be_traversed(self):
        alias = self.root / "alias"
        self.symlink(alias, self.root / "models")
        before = self.snapshot()
        factory = lambda root: cleanup.prepare_directory(root, "alias")
        with patch.object(cleanup, "RESET_HANDLERS", (*cleanup.RESET_HANDLERS, factory)):
            with self.assertRaises(ValueError):
                cleanup.run(root=self.root)
        self.assertEqual(before, self.snapshot())

    def test_linked_input_docs_aborts_before_deleting_its_target(self):
        sources = self.root / "data/input_docs"
        sources.rename(self.root / "original_sources")
        self.symlink(sources, self.root / "data/raw")
        before = self.snapshot()
        with self.assertRaises(ValueError):
            cleanup.run(root=self.root)
        self.assertEqual(before, self.snapshot())

    def test_active_log_is_truncated_and_remains_writable(self):
        path = self.root / "logs/pipeline.log"
        handler = logging.FileHandler(path, encoding="utf-8")
        rag_logger = logging.getLogger("rag")
        rag_logger.addHandler(handler)
        try:
            stats = self.run_cleanup()
            self.assertEqual(stats["errors"], 0)
            self.assertNotIn("old pipeline messages", path.read_text(encoding="utf-8"))
            # assertLogs временно заменяет handlers дочернего логгера.
            cleanup.logger.info("new reset log")
            handler.flush()
            self.assertIn("new reset log", path.read_text(encoding="utf-8"))
        finally:
            rag_logger.removeHandler(handler)
            handler.close()

    def test_future_storage_handler_is_skipped_in_dry_run(self):
        reset_database = Mock()
        factory = lambda root: cleanup.ResetStep("future_db", records=7, reset=reset_database)
        with patch.object(cleanup, "RESET_HANDLERS", (*cleanup.RESET_HANDLERS, factory)):
            self.assertEqual(self.run_cleanup(dry_run=True)["records"], 8)
            reset_database.assert_not_called()
            self.assertEqual(self.run_cleanup()["records"], 8)
            reset_database.assert_called_once_with()

    def test_failed_storage_reset_is_reported_and_main_returns_nonzero(self):
        def fail():
            raise PermissionError("blocked")

        factory = lambda root: cleanup.ResetStep("future_db", records=7, reset=fail)
        with patch.object(cleanup, "RESET_HANDLERS", (*cleanup.RESET_HANDLERS, factory)):
            stats = self.run_cleanup()
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["records"], 1)
        with patch.object(cleanup, "run", return_value=stats), patch("sys.argv", ["clear_my_system.py"]):
            self.assertEqual(cleanup.main(), 1)

    def test_main_reports_problem_path_without_a_console_traceback(self):
        blocked = cleanup.PROJECT_ROOT / "data/embeddings/blocked_snapshot"
        error = PermissionError(13, "denied", str(blocked))
        with patch.object(cleanup, "run", side_effect=error), patch("sys.argv", ["clear_my_system.py"]):
            with self.assertLogs("rag.purge", level="ERROR") as captured:
                self.assertEqual(cleanup.main(), 1)
        self.assertIn("data/embeddings/blocked_snapshot", captured.output[0])
        self.assertNotIn("Traceback", captured.output[0])

    def test_failed_file_deletion_does_not_hide_error_or_stop_other_groups(self):
        original = cleanup.clear_file
        blocked = self.root / "data/processed/documents.jsonl"

        def clear(path, root):
            if path == blocked:
                raise PermissionError("blocked")
            return original(path, root)

        with patch.object(cleanup, "clear_file", side_effect=clear):
            stats = self.run_cleanup()
        self.assertGreater(stats["errors"], 0)
        self.assertEqual(stats["files"], len(self.generated) - 1)
        self.assertTrue(blocked.exists())
        self.assertFalse((self.root / "models/huggingface/weights.bin").exists())
        self.assertEqual((self.root / "registry.json").read_text().strip(), "{}")


if __name__ == "__main__":
    unittest.main()
