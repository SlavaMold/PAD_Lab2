import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.chinking import fixed_size, overlap, paragraphs, sections
from src.chinking.config import ChunkingError, effective_parameters
from src.chinking.processor import chunk_document
from src.chinking.run_chunking import choose_method, run
from src.common.documents import text_hash
from src.common.paths import PROJECT_ROOT


def document(text, document_id="recipe-1"):
    return {
        "schema_version": 1, "document_id": document_id, "title": "Овощи",
        "source": "recipes.doc", "source_id": f"recipes.doc::{document_id}", "source_type": "doc",
        "content": text, "content_hash": text_hash(text),
        "quality_flags": ["heuristic_instruction_match"],
        "sources": [{"source": "recipes.doc"}, {"source": "https://example.com/recipe"}],
    }


class StrategyTests(unittest.TestCase):
    def test_fixed_covers_text_without_overlap_or_losing_characters(self):
        text = "Морковь — 500 г. Запекать при 180 °C 25 минут."
        spans = fixed_size.split(text, chunk_size=12)
        self.assertEqual("".join(text[s.start:s.end] for s in spans), text)
        self.assertTrue(all(s.end - s.start <= 12 for s in spans))
        self.assertTrue(all(left.end == right.start for left, right in zip(spans, spans[1:])))

    def test_overlap_is_exact_and_does_not_emit_redundant_tail(self):
        text = "0123456789abcdefghij"
        spans = overlap.split(text, chunk_size=12, chunk_overlap=4)
        self.assertEqual([(s.start, s.end) for s in spans], [(0, 12), (8, 20)])
        self.assertEqual(text[spans[0].end - 4:spans[0].end], text[spans[1].start:spans[1].start + 4])
        self.assertEqual(overlap.split(text, chunk_size=12, chunk_overlap=0), fixed_size.split(text, chunk_size=12))

    def test_short_document_stays_one_chunk(self):
        self.assertEqual(len(overlap.split("Овощи", chunk_size=800, chunk_overlap=150)), 1)

    def test_paragraphs_keep_multiline_lists_and_attach_standalone_title(self):
        text = "Овощи\n\nМорковь — 500 г\nМасло — 1 ст. л.\n\nЗапекать 25 минут."
        spans = paragraphs.split(text, title="Овощи")
        self.assertEqual(len(spans), 2)
        self.assertIn("Морковь — 500 г\nМасло", text[spans[0].start:spans[0].end])
        self.assertEqual(text[spans[1].start:spans[1].end], "Запекать 25 минут.")

    def test_natural_boundaries_are_not_silently_replaced_by_fixed_windows(self):
        text = "Очень длинный абзац. " * 100
        self.assertEqual(len(paragraphs.split(text, chunk_size=50)), 1)
        self.assertEqual(len(sections.split(text, chunk_size=50)), 1)

    def test_sections_track_nested_headings_and_preserve_preface(self):
        text = "Овощи\nОписание рецепта.\n\n## Состав\nМорковь — 500 г.\n\n## Приготовление\nПодготовить овощи.\n\n### В духовке\nЗапекать 25 минут."
        spans = sections.split(text, title="Овощи")
        self.assertEqual([s.section_path for s in spans], [(), ("Состав",), ("Приготовление",), ("Приготовление", "В духовке")])
        self.assertIn("Описание рецепта", text[spans[0].start:spans[0].end])
        self.assertIn("### В духовке", text[spans[-1].start:spans[-1].end])

    def test_chunk_ids_offsets_context_and_provenance(self):
        item = document("Овощи\n\n## Состав\nМорковь — 500 г\n\n## Приготовление\nЗапекать 25 минут.")
        chunks = chunk_document(item, "sections", {})
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks, chunk_document(item, "sections", {}))
        self.assertEqual(len({c["chunk_id"] for c in chunks}), len(chunks))
        for chunk in chunks:
            self.assertEqual(chunk["content"], item["content"][chunk["start_char"]:chunk["end_char"]])
            self.assertEqual(chunk["sources"], item["sources"])
            self.assertEqual(chunk["quality_flags"], item["quality_flags"])
            self.assertTrue(chunk["embedding_text"].startswith(item["title"]))
            self.assertEqual(chunk["char_count"], len(chunk["content"]))
        changed = document(item["content"] + " Подать тёплыми.")
        self.assertNotEqual(chunks[0]["chunk_id"], chunk_document(changed, "sections", {})[0]["chunk_id"])
        self.assertNotEqual(
            chunk_document(item, "fixed_size", {"chunk_size": 20})[0]["chunk_id"],
            chunk_document(item, "fixed_size", {"chunk_size": 25})[0]["chunk_id"],
        )

    def test_invalid_parameters_are_rejected(self):
        for size, amount in ((0, 0), (10, -1), (10, 10), (10, 11), (True, 0)):
            with self.subTest(size=size, overlap=amount), self.assertRaises(ChunkingError):
                effective_parameters("overlap", {"chunk_size": size, "chunk_overlap": amount})


class ChunkingRunTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.input_path = self.root / "documents.jsonl"
        self.documents = [
            document("Овощи\n\n## Состав\nМорковь — 500 г\n\n## Приготовление\nЗапекать 25 минут."),
            document("Овощи\n\nПервый абзац с инструкциями.\n\nВторой абзац с подробным описанием.", "recipe-2"),
        ]
        self.input_path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in self.documents), encoding="utf-8")
        self.config = self.root / "chunking.yaml"
        self.output = self.root / "chunked"
        self.config.write_text(json.dumps({
            "input_path": str(self.input_path), "output_dir": str(self.output),
            "chunk_size": 40, "chunk_overlap": 10,
        }), encoding="utf-8")

    def execute(self, method="all", **kwargs):
        with self.assertLogs("rag.chunking", level="INFO"):
            return run(method, self.config, **kwargs)

    def test_all_methods_share_one_corpus_and_keep_documents_separate(self):
        result = self.execute()
        self.assertEqual(result["methods"], 4)
        reports = [json.loads(p.read_text(encoding="utf-8")) for p in self.output.rglob("report.json")]
        self.assertEqual(len(reports), 4)
        self.assertEqual(len({r["input_hash"] for r in reports}), 1)
        self.assertEqual(len({r["dataset_id"] for r in reports}), 4)
        by_id = {d["document_id"]: d for d in self.documents}
        for path in self.output.rglob("chunks.jsonl"):
            chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual({c["document_id"] for c in chunks}, set(by_id))
            for chunk in chunks:
                original = by_id[chunk["document_id"]]["content"]
                self.assertEqual(original[chunk["start_char"]:chunk["end_char"]], chunk["content"])

    def test_repeat_keeps_chunk_file_and_different_sizes_coexist(self):
        self.execute("fixed_size")
        path = self.output / "fixed_size/chars_40/chunks.jsonl"
        original = path.read_bytes()
        timestamp = path.stat().st_mtime_ns
        self.execute("fixed_size")
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(path.stat().st_mtime_ns, timestamp)
        self.execute("fixed_size", chunk_size=60)
        self.assertTrue((self.output / "fixed_size/chars_60/chunks.jsonl").exists())
        self.assertEqual(path.read_bytes(), original)

    def test_corrupt_input_or_bad_overlap_preserves_existing_chunks(self):
        self.execute()
        before = {p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        with self.assertRaises(ChunkingError):
            self.execute(chunk_overlap=40)
        self.documents[0]["content"] = "Изменено без пересчёта хеша"
        self.input_path.write_text(json.dumps(self.documents[0]), encoding="utf-8")
        with self.assertRaises(ChunkingError):
            self.execute()
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_duplicate_ids_and_empty_corpus_are_rejected(self):
        first = json.dumps(self.documents[0])
        for content in ("", first + "\n" + first):
            self.input_path.write_text(content, encoding="utf-8")
            with self.subTest(content=bool(content)), self.assertRaises(ChunkingError):
                self.execute()
        self.assertFalse(self.output.exists())

    def test_menu_reprompts_and_can_skip(self):
        with patch("builtins.input", side_effect=["wrong", "2"]), patch("builtins.print"):
            self.assertEqual(choose_method(), "overlap")
        with patch("builtins.input", return_value="0"), patch("builtins.print"):
            self.assertIsNone(choose_method())

    def test_pipeline_menu_from_src_and_chunk_script_directly(self):
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        result = subprocess.run(
            [sys.executable, "run_pipeline.py", "--chunk-only", "--chunking-config", str(self.config)],
            cwd=PROJECT_ROOT / "src", env=environment, input="5\n", capture_output=True,
            text=True, encoding="utf-8", timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Выберите способ", result.stdout)
        self.assertEqual(len(list(self.output.rglob("chunks.jsonl"))), 4)
        direct = subprocess.run(
            [sys.executable, "run_chunking.py", "--method", "sections", "--config", str(self.config)],
            cwd=PROJECT_ROOT / "src/chinking", env=environment, capture_output=True,
            text=True, encoding="utf-8", timeout=20,
        )
        self.assertEqual(direct.returncode, 0, direct.stdout + direct.stderr)
        self.assertIn("без изменений", direct.stdout)


if __name__ == "__main__":
    unittest.main()
