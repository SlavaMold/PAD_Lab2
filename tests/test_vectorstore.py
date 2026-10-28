import json
import os
import subprocess
import sys
import tempfile
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from qdrant_client import QdrantClient, models

from src import clear_my_system
from src.common.documents import text_hash
from src.common.paths import PROJECT_ROOT
from src.embeddings.config import DEFAULTS, encoder_spec, fingerprint
from src.embeddings.storage import save_embeddings
from src.vectorstore.cleanup import prepare_reset
from src.vectorstore.client import alias_targets, open_client
from src.vectorstore.config import VectorStoreError, load_config
from src.vectorstore.indexer import collection_alias
from src.vectorstore.run_indexing import run
from src.vectorstore.search import run_query


class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.config_path = self.root / "config/qdrant.yaml"
        self.config_path.parent.mkdir()
        self.settings = {
            "mode": "local", "collection_prefix": "test_recipes",
            "input_dir": str(self.root / "data/embeddings/bge_m3"),
            "output_dir": str(self.root / "data/vectorstore"),
            "local_path": str(self.root / "data/qdrant"), "batch_size": 2,
        }
        self.config_path.write_text(json.dumps(self.settings), encoding="utf-8")
        self.config = load_config(self.config_path, root=self.root)
        # В тестах пути внутри временного data/, а не рабочего проекта.
        self.config_patch = patch("src.vectorstore.run_indexing.load_config", return_value=self.config)
        self.config_patch.start()
        self.addCleanup(self.config_patch.stop)
        self.search_config_patch = patch("src.vectorstore.search.load_config", return_value=self.config)
        self.search_config_patch.start()
        self.addCleanup(self.search_config_patch.stop)
        self.embedding_config = self.root / "embeddings.yaml"
        self.embedding_config.write_text(json.dumps({"local_files_only": True}), encoding="utf-8")
        self.model = encoder_spec(DEFAULTS)
        self.model_fingerprint = fingerprint(self.model)
        self.folder = self.root / "data/embeddings/bge_m3/fixed_size/chars_800"
        self.rows = []
        for index, content in enumerate(("Морковь — 500 г. " * 35, "Курицу запекать 25 минут.", "Овощи перемешать с маслом.")):
            self.rows.append({
                "chunk_id": f"chunk-{index}", "document_id": f"recipe-{index}",
                "method": "fixed_size", "parameters": {"chunk_size": 800},
                "title": ("Морковь", "Курица", "Овощи")[index], "content": content,
                "embedding_text": content, "content_hash": text_hash(content),
                "source": "https://example.org/recipe?token=hidden-token", "source_type": "web",
                "sources": [{"source": "original.doc", "document_id": f"recipe-{index}"}],
            })
        self.save()
        self.alias = collection_alias(self.config, "fixed_size", {"chunk_size": 800})
        self.query_encoder = Mock()
        self.query_encoder.encode_query.return_value = np.eye(1, 1024, dtype=np.float32)[0]

    def save(self, rows=None, folder=None, method="fixed_size", parameters=None):
        rows = self.rows if rows is None else rows
        vectors = np.eye(len(rows), 1024, dtype=np.float32)
        save_embeddings(folder or self.folder, vectors, rows, {
            "model": self.model, "model_fingerprint": self.model_fingerprint,
            "input_hash": text_hash(json.dumps(rows)), "chunking_method": method,
            "chunking_parameters": parameters if parameters is not None else {"chunk_size": 800},
        })

    def index(self, **kwargs):
        with self.assertLogs("rag.vectorstore", level="INFO"):
            return run(config_path=self.config_path, **kwargs)

    def query(self, **kwargs):
        with self.assertLogs("rag.vectorstore", level="INFO") as captured:
            result = run_query("Как приготовить морковь?", config_path=self.config_path,
                               embeddings_config=self.embedding_config, encoder=self.query_encoder, **kwargs)
        return result, captured.output

    def test_loads_real_qdrant_points_with_uuids_vectors_and_source_metadata(self):
        result = self.index()
        self.assertEqual((result["points"], result["uploaded"], result["errors"]), (3, 3, 0))
        with open_client(self.config) as client:
            points, _ = client.scroll(self.alias, limit=10, with_vectors=True)
            self.assertEqual(len(points), 3)
            self.assertEqual({point.payload["chunk_id"] for point in points}, {row["chunk_id"] for row in self.rows})
            for point in points:
                uuid.UUID(str(point.id))
                self.assertEqual(len(point.vector), 1024)
                self.assertEqual(point.payload["model_fingerprint"], self.model_fingerprint)
                self.assertTrue(point.payload["sources"])
        report = json.loads((self.root / "data/vectorstore/index_report.json").read_text())
        self.assertEqual(report["stats"]["points"], 3)

    def test_repeated_indexing_has_no_duplicates_and_does_not_upload(self):
        first = self.index()
        second = self.index()
        self.assertEqual(second["uploaded"], 0)
        self.assertEqual(second["unchanged"], 1)
        self.assertEqual(first["results"][0]["collection"], second["results"][0]["collection"])
        with open_client(self.config) as client:
            self.assertEqual(len(client.get_collections().collections), 1)

    def test_forced_rebuild_replaces_collection_without_duplicates(self):
        old = self.index()["results"][0]["collection"]
        result = self.index(rebuild=True)
        self.assertEqual(result["uploaded"], 3)
        self.assertNotEqual(result["results"][0]["collection"], old)
        with open_client(self.config) as client:
            self.assertEqual(len(client.get_collections().collections), 1)
            self.assertEqual(client.count(self.alias).count, 3)

    def test_duplicate_variants_abort_before_any_publication(self):
        duplicate = self.root / "data/embeddings/duplicate"
        self.save(folder=duplicate)
        with self.assertLogs("rag.vectorstore"), self.assertRaises(VectorStoreError):
            run(config_path=self.config_path, input_paths=[self.folder, duplicate])
        self.assertFalse(Path(self.config["local_path"]).exists())

    def test_connection_failure_is_saved_in_report_and_returns_error_count(self):
        with patch("src.vectorstore.run_indexing.open_client", side_effect=VectorStoreError("база недоступна")):
            result = self.index()
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["points"], 0)
        report = json.loads((self.root / "data/vectorstore/index_report.json").read_text())
        self.assertEqual(report["stats"]["errors"], 1)
        self.assertEqual(report["results"][0]["stage"], "connection")

    def test_new_snapshot_removes_stale_chunks_and_old_collection(self):
        old = self.index()["results"][0]["collection"]
        self.rows.pop()
        self.save()
        result = self.index()
        self.assertEqual(result["points"], 2)
        with open_client(self.config) as client:
            self.assertFalse(client.collection_exists(old))
            self.assertEqual(client.count(self.alias, exact=True).count, 2)

    def test_changed_payload_is_republished_without_reencoding(self):
        old = self.index()["results"][0]["collection"]
        self.rows[0]["sources"].append({"source": "second.doc"})
        self.save()
        result = self.index()
        self.assertNotEqual(result["results"][0]["collection"], old)
        response, _ = self.query(top_k=1)
        self.assertEqual(response["hits"][0]["payload"]["sources"][-1]["source"], "second.doc")

    def test_failed_batch_preserves_previous_collection_and_removes_staging(self):
        old = self.index()["results"][0]["collection"]
        self.rows[0]["title"] = "Изменённое название"
        self.save()
        with patch.object(QdrantClient, "upsert", side_effect=OSError("simulated failure")):
            self.assertEqual(self.index()["errors"], 1)
        with open_client(self.config) as client:
            self.assertEqual(alias_targets(client)[self.alias], old)
            self.assertEqual(len(client.get_collections().collections), 1)
            self.assertEqual(client.count(old, exact=True).count, 3)

    def test_lost_alias_response_never_deletes_already_published_collection(self):
        self.index()
        self.rows[0]["title"] = "Новое название"
        self.save()
        original = QdrantClient.update_collection_aliases

        def publish_then_fail(client, *args, **kwargs):
            original(client, *args, **kwargs)
            raise ConnectionError("lost response")

        with patch.object(QdrantClient, "update_collection_aliases", publish_then_fail):
            self.assertEqual(self.index()["errors"], 1)
        response, _ = self.query(top_k=1)
        self.assertEqual(response["hits"][0]["payload"]["title"], "Новое название")

    def test_corrupt_embeddings_cannot_replace_published_collection(self):
        old = self.index()["results"][0]["collection"]
        manifest = json.loads((self.folder / "manifest.json").read_text())
        (self.folder / manifest["artifacts"]["vectors"]["path"]).write_bytes(b"broken")
        self.assertEqual(self.index()["errors"], 1)
        with open_client(self.config) as client:
            self.assertEqual(alias_targets(client)[self.alias], old)

    def test_strategies_use_separate_collections(self):
        folder = self.root / "data/embeddings/bge_m3/sections/natural"
        rows = [{**row, "method": "sections", "parameters": {}, "chunk_id": f"section-{index}"}
                for index, row in enumerate(self.rows)]
        self.save(rows, folder=folder, method="sections", parameters={})
        result = self.index()
        self.assertEqual((result["datasets"], result["points"]), (2, 6))
        with open_client(self.config) as client:
            self.assertEqual(len(alias_targets(client)), 2)

    def test_query_returns_ranked_full_content_but_bounded_console_previews(self):
        self.index()
        result, logs = self.query(top_k=3)
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["hits"][0]["payload"]["chunk_id"], "chunk-0")
        self.assertAlmostEqual(result["hits"][0]["score"], 1)
        self.assertNotIn("hidden-token", "\n".join(logs))
        preview = [line for line in logs if "Текст |" in line]
        self.assertEqual(len(preview), 3)
        self.assertTrue(all(len(line) < 185 for line in preview))
        saved = json.loads((self.root / "data/vectorstore/query_result.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["hits"][0]["payload"]["content"], self.rows[0]["content"])
        self.assertEqual(saved["errors"], 0)

    def test_query_supports_payload_filters_and_empty_results(self):
        self.index()
        result, _ = self.query(document_id="recipe-1")
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["hits"][0]["payload"]["document_id"], "recipe-1")
        result, logs = self.query(document_id="missing")
        self.assertEqual(result["hits"], [])
        self.assertIn("Подходящих фрагментов нет", "\n".join(logs))
        self.query_encoder.encode_query.return_value *= -1
        result, _ = self.query(score_threshold=0.5)
        self.assertEqual(result["count"], 0)

    def test_query_rejects_model_mismatch_before_loading_encoder(self):
        self.index()
        self.embedding_config.write_text(json.dumps({"max_seq_length": 1024}), encoding="utf-8")
        with self.assertRaises(VectorStoreError):
            self.query()
        self.query_encoder.encode_query.assert_not_called()

    def test_query_refuses_alias_pointing_to_another_chunking_strategy(self):
        self.index()
        folder = self.root / "data/embeddings/bge_m3/sections/natural"
        rows = [{**row, "method": "sections", "parameters": {}} for row in self.rows]
        self.save(rows, folder=folder, method="sections", parameters={})
        self.index()
        with open_client(self.config) as client:
            section_alias = collection_alias(self.config, "sections", {})
            target = alias_targets(client)[section_alias]
            client.update_collection_aliases(change_aliases_operations=[
                models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=self.alias)),
                models.CreateAliasOperation(create_alias=models.CreateAlias(alias_name=self.alias, collection_name=target)),
            ])
        with self.assertRaises(VectorStoreError):
            self.query()
        self.query_encoder.encode_query.assert_not_called()

    def test_query_rejects_missing_collection_and_invalid_parameters(self):
        with self.assertRaises(VectorStoreError):
            self.query()
        for options in ({"top_k": 0}, {"top_k": True}, {"score_threshold": float("nan")}, {"score_threshold": 2}):
            with self.subTest(options=options), self.assertRaises(VectorStoreError):
                run_query("вопрос", **options)

    def test_local_reset_dry_run_preserves_database_then_full_reset_clears_it(self):
        self.index()
        source = self.root / "data/input_docs/original.doc"
        source.parent.mkdir()
        source.write_text("source")
        before = {path: path.read_bytes() for path in (self.root / "data").rglob("*") if path.is_file()}
        with self.assertLogs("rag.purge"):
            clear_my_system.run(dry_run=True, root=self.root)
        self.assertEqual(before, {path: path.read_bytes() for path in before})
        with self.assertLogs("rag.purge"):
            result = clear_my_system.run(root=self.root)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(source.read_text(), "source")
        self.assertFalse((self.root / "data/qdrant").exists())

    def test_server_reset_plans_without_mutation_and_preserves_foreign_collections(self):
        self.index()
        server_config = {**self.config, "mode": "server"}
        with open_client(self.config) as client:
            client.create_collection("foreign", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))

            @contextmanager
            def use_existing(config):
                yield client

            with patch("src.vectorstore.cleanup.load_config", return_value=server_config), \
                    patch("src.vectorstore.cleanup.open_client", use_existing):
                step = prepare_reset(self.root, clear_my_system.ResetStep)
                self.assertEqual(step.records, 3)
                self.assertEqual(client.count(self.alias).count, 3)
                step.reset()
            self.assertEqual([item.name for item in client.get_collections().collections], ["foreign"])

    def test_unavailable_server_aborts_master_reset_before_local_deletion(self):
        server_config = {**self.config, "mode": "server"}
        before = (self.folder / "manifest.json").read_bytes()
        with patch("src.vectorstore.cleanup.load_config", return_value=server_config), \
                patch("src.vectorstore.cleanup.open_client", side_effect=VectorStoreError("база недоступна")):
            with self.assertRaises(VectorStoreError):
                clear_my_system.run(root=self.root)
        self.assertEqual((self.folder / "manifest.json").read_bytes(), before)

    def test_database_reset_failure_keeps_local_files_for_retry(self):
        before = (self.folder / "manifest.json").read_bytes()

        def fail():
            raise PermissionError("blocked")

        handlers = (lambda root: clear_my_system.ResetStep("Qdrant", reset=fail),
                    clear_my_system.prepare_data)
        with patch.object(clear_my_system, "RESET_HANDLERS", handlers), self.assertLogs("rag.purge"):
            result = clear_my_system.run(root=self.root)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["files"], 0)
        self.assertEqual((self.folder / "manifest.json").read_bytes(), before)

    def test_reset_refuses_prefixed_collections_without_project_ownership(self):
        self.index()
        with open_client(self.config) as client:
            collision = self.config["collection_prefix"] + "__foreign"
            client.create_collection(collision, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))

            @contextmanager
            def use_existing(config):
                yield client

            with patch("src.vectorstore.cleanup.load_config", return_value={**self.config, "mode": "server"}), \
                    patch("src.vectorstore.cleanup.open_client", use_existing), self.assertRaises(VectorStoreError):
                prepare_reset(self.root, clear_my_system.ResetStep)
            self.assertEqual(client.count(self.alias).count, 3)
            self.assertTrue(client.collection_exists(collision))

    def test_cli_runs_from_vectorstore_and_pipeline_indexes_only_ready_vectors(self):
        # Эти CLI читают конфиг сами; для них root — рабочий проект, local_path обязан быть в его data/.
        # Копируем минимальный проект во временный root, чтобы не создавать рабочую БД.
        import shutil

        for name in ("vectorstore", "common", "embeddings", "chinking"):
            shutil.copytree(PROJECT_ROOT / "src" / name, self.root / "src" / name,
                            ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(PROJECT_ROOT / "src/run_pipeline.py", self.root / "src/run_pipeline.py")
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        for args, working in ((["run_indexing.py", "--config", str(self.config_path)], self.root / "src/vectorstore"),
                              (["run_pipeline.py", "--index-only", "--vectorstore-config", str(self.config_path)], self.root / "src")):
            result = subprocess.run([sys.executable, *args], cwd=working, env=environment,
                                    capture_output=True, text=True, encoding="utf-8", timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("записей: 3", result.stdout)
        for args, working in ((["test_query.py", "--top-k", "0"], self.root / "src/vectorstore"),
                              (["-m", "src.vectorstore.test_query", "--top-k", "0"], self.root)):
            result = subprocess.run([sys.executable, *args], cwd=working, env=environment,
                                    capture_output=True, text=True, encoding="utf-8", timeout=30)
            self.assertEqual(result.returncode, 1)
            self.assertIn("top_k", result.stdout)
            self.assertNotIn("Traceback", result.stdout + result.stderr)


class VectorStorePipelineTests(unittest.TestCase):
    def test_pipeline_passes_only_current_embedding_datasets_to_indexer(self):
        from src.run_pipeline import main

        folder = "data/embeddings/bge_m3/sections/natural"
        with patch("sys.argv", ["run_pipeline.py", "--embeddings-only"]), \
                patch("src.embeddings.run_embeddings.run", return_value={"errors": 0, "results": [{"path": folder}]}), \
                patch("src.vectorstore.run_indexing.run", return_value={"errors": 0}) as index, \
                self.assertLogs("rag.pipeline"):
            self.assertEqual(main(), 0)
        self.assertEqual(index.call_args.kwargs["input_paths"], [folder])

    def test_embedding_errors_prevent_indexing_and_database_errors_return_nonzero(self):
        from src.run_pipeline import main

        for embedding_errors in (1, 0):
            with self.subTest(embedding_errors=embedding_errors), \
                    patch("sys.argv", ["run_pipeline.py", "--embeddings-only"]), \
                    patch("src.embeddings.run_embeddings.run", return_value={"errors": embedding_errors, "results": [{"path": "folder"}]}), \
                    patch("src.vectorstore.run_indexing.run", return_value={"errors": 1}) as index, \
                    self.assertLogs("rag.pipeline"):
                self.assertEqual(main(), 1)
            self.assertEqual(index.call_count, int(embedding_errors == 0))


if __name__ == "__main__":
    unittest.main()
