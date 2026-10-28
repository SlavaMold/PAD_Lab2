import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.common.documents import text_hash
from src.common.paths import PROJECT_ROOT
from src.embeddings.bge_encoder import BGEEncoder, validate_vectors
from src.embeddings.config import DEFAULTS, EmbeddingError, encoder_spec, fingerprint
from src.embeddings.run_embeddings import run
from src.embeddings.storage import load_embeddings


class FakeEncoder:
    """Только для проверки хранения/кеша; не заменяет BGE в продукте."""
    device = "test"

    def __init__(self):
        self.texts = []

    def encode_texts(self, texts):
        self.texts.extend(texts)
        vectors = []
        for text in texts:
            vector = np.random.default_rng(int(text_hash(text)[:8], 16)).normal(size=1024).astype(np.float32)
            vectors.append(vector / np.linalg.norm(vector))
        return np.stack(vectors)


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "embeddings"
        self.input_dir = self.root / "chunked"
        self.config = self.root / "embeddings.yaml"
        self.settings = {
            "input_dir": str(self.input_dir), "output_dir": str(self.output),
            "cache_dir": str(self.output / ".cache"), "model_cache_dir": str(self.root / "models"),
            "batch_size": 2,
        }
        self.write_config()
        self.path = self.make_chunks("fixed_size", {"chunk_size": 800}, "chars_800")

    def write_config(self):
        self.config.write_text(json.dumps(self.settings), encoding="utf-8")

    def make_chunks(self, method, parameters, variant):
        path = self.input_dir / method / variant / "chunks.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for index, text in enumerate(("Морковь — 500 г.", "Запекать при 180 °C 25 минут.")):
            rows.append({
                "schema_version": 1, "chunk_id": f"{method}-{index}", "document_id": "recipe-1",
                "content": text, "content_hash": text_hash(text), "embedding_text": f"Овощи\n\n{text}",
                "title": "Овощи", "method": method, "parameters": parameters,
                "sources": [{"source": "recipes.doc"}],
            })
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return path

    def execute(self, encoder=None, **kwargs):
        with self.assertLogs("rag.embeddings", level="INFO"):
            return run(config_path=self.config, encoder=encoder or FakeEncoder(), **kwargs)

    @property
    def folder(self):
        return self.output / "bge_m3/fixed_size/chars_800"

    def change_row(self, mutate):
        rows = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]
        mutate(rows[0])
        self.path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    def test_matrix_order_metadata_and_cross_strategy_cache(self):
        self.make_chunks("sections", {}, "natural")
        encoder = FakeEncoder()
        stats = self.execute(encoder)
        self.assertEqual((stats["vectors"], stats["encoded_texts"], stats["cached"]), (4, 2, 2))
        self.assertEqual(len(encoder.texts), 2)
        vectors, chunks, manifest = load_embeddings(self.folder)
        self.assertEqual(vectors.shape, (2, 1024))
        self.assertEqual(vectors.dtype, np.float32)
        self.assertTrue(np.allclose(np.linalg.norm(vectors, axis=1), 1))
        self.assertEqual([chunk["chunk_id"] for chunk in chunks], ["fixed_size-0", "fixed_size-1"])
        self.assertEqual(chunks[0]["sources"], [{"source": "recipes.doc"}])
        self.assertEqual(manifest["model"]["revision"], DEFAULTS["revision"])

    def test_repeat_uses_saved_artifacts_without_loading_model(self):
        self.execute()
        before = (self.folder / "manifest.json").read_bytes()
        with patch("src.embeddings.bge_encoder.BGEEncoder._load", side_effect=AssertionError("model must stay unloaded")):
            stats = self.execute(BGEEncoder({**DEFAULTS, **self.settings}))
        self.assertEqual((stats["new"], stats["cached"], stats["encoded_texts"]), (0, 2, 0))
        self.assertEqual((self.folder / "manifest.json").read_bytes(), before)

    def test_metadata_change_reuses_vectors_and_keeps_previous_snapshot(self):
        self.execute()
        original_vectors, _, original_manifest = load_embeddings(self.folder)
        old_path = self.folder / original_manifest["artifacts"]["vectors"]["path"]
        self.change_row(lambda row: row["sources"].append({"source": "second.doc"}))
        encoder = FakeEncoder()
        stats = self.execute(encoder)
        vectors, chunks, manifest = load_embeddings(self.folder)
        self.assertEqual(stats["encoded_texts"], 0)
        np.testing.assert_array_equal(vectors, original_vectors)
        self.assertEqual(len(chunks[0]["sources"]), 2)
        self.assertNotEqual(manifest["input_hash"], original_manifest["input_hash"])
        self.assertTrue(old_path.exists())

    def test_changed_embedding_text_recomputes_only_one_vector(self):
        self.execute()
        self.change_row(lambda row: row.update(embedding_text="Новое название\n\nМорковь — 500 г."))
        encoder = FakeEncoder()
        stats = self.execute(encoder)
        self.assertEqual((stats["new"], stats["cached"], len(encoder.texts)), (1, 1, 1))

    def test_model_configuration_invalidates_cache(self):
        self.execute()
        self.settings["max_seq_length"] = 4096
        self.write_config()
        encoder = FakeEncoder()
        stats = self.execute(encoder)
        self.assertEqual((stats["new"], stats["cached"], len(encoder.texts)), (2, 0, 2))

    def test_corrupt_matrix_and_cache_are_repaired(self):
        self.execute()
        _, rows, manifest = load_embeddings(self.folder)
        (self.folder / manifest["artifacts"]["vectors"]["path"]).write_bytes(b"broken")
        cache_file = self.output / ".cache" / manifest["model_fingerprint"] / f"{text_hash(rows[0]['embedding_text'])}.npy"
        cache_file.write_bytes(b"broken")
        encoder = FakeEncoder()
        stats = self.execute(encoder)
        self.assertEqual((stats["errors"], stats["encoded_texts"]), (0, 1))
        self.assertEqual(load_embeddings(self.folder)[0].shape, (2, 1024))

    def test_failed_publication_preserves_previous_complete_dataset(self):
        self.execute()
        original = (self.folder / "manifest.json").read_bytes()
        self.change_row(lambda row: row.update(title="Изменённое название"))
        from src.embeddings import storage
        original_write = storage.write_json_atomic

        def fail_pointer(path, value):
            if path == self.folder / "manifest.json":
                raise OSError("simulated publication failure")
            return original_write(path, value)

        with patch("src.embeddings.storage.write_json_atomic", side_effect=fail_pointer):
            stats = self.execute()
        self.assertEqual(stats["errors"], 1)
        self.assertEqual((self.folder / "manifest.json").read_bytes(), original)
        self.assertEqual(load_embeddings(self.folder)[0].shape, (2, 1024))

    def test_bad_vectors_are_never_published_or_cached(self):
        encoder = SimpleNamespace(encode_texts=lambda texts: np.full((len(texts), 1024), np.nan, dtype=np.float32))
        stats = self.execute(encoder)
        self.assertEqual(stats["errors"], 1)
        self.assertFalse((self.folder / "manifest.json").exists())
        self.assertFalse(list((self.output / ".cache").rglob("*.npy")))

    def test_corrupt_input_does_not_replace_saved_dataset(self):
        self.execute()
        before = (self.folder / "manifest.json").read_bytes()
        self.change_row(lambda row: row.update(content="Изменено без хеша"))
        with self.assertRaises(EmbeddingError):
            self.execute()
        self.assertEqual((self.folder / "manifest.json").read_bytes(), before)

    def test_direct_script_and_pipeline_can_reuse_results_offline(self):
        self.execute()
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment["HF_HUB_OFFLINE"] = "1"
        for command, cwd in (
            (["run_embeddings.py", "--input", str(self.path), "--config", str(self.config), "--local-files-only"], PROJECT_ROOT / "src/embeddings"),
            (["run_pipeline.py", "--embeddings-only", "--skip-vectorstore", "--embeddings-config", str(self.config)], PROJECT_ROOT / "src"),
        ):
            with self.subTest(command=command):
                result = subprocess.run([sys.executable, *command], cwd=cwd, env=environment,
                                        capture_output=True, text=True, encoding="utf-8", timeout=20)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("без изменений", result.stdout)
                self.assertFalse((self.root / "models").exists())


class EncoderTests(unittest.TestCase):
    def test_full_pipeline_embeds_only_current_chunking_results(self):
        from src.run_pipeline import main
        selected = "data/chunked/sections/natural/chunks.jsonl"
        with (
            patch("sys.argv", ["run_pipeline.py", "--skip-grabber", "--chunking-method", "sections"]),
            patch("src.preprocessing.run_preprocessing.run", return_value={"errors": 0}),
            patch("src.preprocessing.run_preprocessing.load_config", return_value={"output_dir": "data/processed"}),
            patch("src.chinking.run_chunking.run", return_value={"errors": 0, "methods": 1, "results": [{"path": selected}]}),
            patch("src.embeddings.run_embeddings.run", return_value={"errors": 0}) as embed,
            self.assertLogs("rag.pipeline", level="INFO"),
        ):
            self.assertEqual(main(), 0)
        self.assertEqual(embed.call_args.kwargs["input_paths"], [selected])

    def test_preprocessing_errors_prevent_downstream_embedding(self):
        from src.run_pipeline import main
        with (
            patch("sys.argv", ["run_pipeline.py", "--skip-grabber"]),
            patch("src.preprocessing.run_preprocessing.run", return_value={"errors": 1}),
            patch("src.preprocessing.run_preprocessing.load_config", return_value={"output_dir": "data/processed"}),
            patch("src.embeddings.run_embeddings.run") as embed,
            self.assertLogs("rag.pipeline", level="INFO"),
        ):
            self.assertEqual(main(), 1)
        embed.assert_not_called()

    def test_long_input_is_rejected_before_encoding(self):
        encoder = BGEEncoder({**DEFAULTS, "max_seq_length": 4})
        model = Mock()
        model.tokenizer.return_value = {"input_ids": [[1] * 5]}
        encoder._model = model
        with self.assertRaises(EmbeddingError):
            encoder.encode_texts(["длинный текст"])
        model.encode.assert_not_called()

    def test_query_uses_same_normalization_and_returns_one_vector(self):
        encoder = BGEEncoder(DEFAULTS)
        model = Mock()
        model.tokenizer.return_value = {"input_ids": [[1, 2, 3]]}
        vector = np.zeros((1, 1024), dtype=np.float32)
        vector[0, 0] = 1
        model.encode.return_value = vector
        encoder._model = model
        query = encoder.encode_query("Что приготовить из моркови?")
        self.assertEqual(query.shape, (1024,))
        self.assertTrue(model.encode.call_args.kwargs["normalize_embeddings"])
        self.assertEqual(model.encode.call_args.kwargs["prompt"], "")

    def test_bad_shapes_nan_zero_and_nonunit_vectors_are_rejected(self):
        for value in (np.zeros((1, 1024)), np.ones((1, 1023)), np.full((1, 1024), np.nan), np.ones((1, 1024))):
            with self.subTest(shape=value.shape), self.assertRaises(EmbeddingError):
                validate_vectors(value, 1, 1024, True)

    def test_batch_size_does_not_change_semantic_fingerprint(self):
        self.assertEqual(fingerprint(encoder_spec(DEFAULTS)), fingerprint(encoder_spec({**DEFAULTS, "batch_size": 1})))


if __name__ == "__main__":
    unittest.main()
