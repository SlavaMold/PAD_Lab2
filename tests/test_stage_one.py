import json
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from docx import Document
from docx.oxml import OxmlElement

from src.common.documents import RawDocument, text_hash
from src.common.logging import CompactFormatter, source_label
from src.grabber.doc_grabber import extract_recipe_cards
from src.grabber.docx_grabber import grab_docx_source
from src.grabber.errors import SourceForbiddenError
from src.grabber.persistence import save_recipes
from src.grabber.registry import Registry
from src.grabber.run_grabber import run as grab
from src.grabber.web_grabber import grab_web_source
from src.preprocessing.cleaning import normalize_text
from src.preprocessing.processor import TooShortDocument, preprocess_document
from src.preprocessing.run_preprocessing import run as preprocess

RECIPE = (
    "Овощи\n\n## Состав\nМорковь — 500 г\nМасло — ½ ст. л.\nСоль — 0.5 ч. л.\n"
    "\n## Приготовление\nПеремешать овощи и масло. Запекать при 180 °C 25 минут."
)


class StageOneTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.registry = Registry(self.root / "registry.json")
        self.raw_dir = self.root / "raw"
        self.output = self.root / "processed"

    def document(self, source="recipes.doc::Овощи", content=RECIPE, **kwargs):
        return RawDocument(source_id=source, source_type="doc", title="Овощи", content=content, **kwargs)

    def store(self, document):
        return self.registry.store(document, self.raw_dir)

    def process(self):
        self.registry.save()
        with self.assertLogs("rag.preprocessing", level="INFO"):
            return preprocess(self.registry.registry_path, output_dir=self.output)

    def read_corpus(self):
        return [json.loads(line) for line in (self.output / "documents.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_raw_round_trip_preserves_metadata_and_stable_id(self):
        first = self.document(extra_metadata={"author": "Автор"})
        self.assertTrue(self.store(first))
        self.registry.save()
        loaded = Registry(self.registry.registry_path).load_document(first.source_id)
        self.assertEqual(loaded.to_dict(), first.to_dict())
        second = self.document(content=RECIPE + "\nПодать тёплыми.")
        self.assertTrue(self.store(second))
        self.assertEqual(first.document_id, second.document_id)
        self.assertNotEqual(first.content_hash, second.content_hash)

    def test_unchanged_document_preserves_updated_at_and_repairs_missing_txt(self):
        first = self.document(fetched_at="2026-09-25T08:00:00+00:00")
        self.store(first)
        second = self.document(fetched_at="2026-10-22T08:00:00+00:00")
        self.assertFalse(self.store(second))
        self.assertEqual(second.updated_at, first.updated_at)
        Path(second.raw_path).unlink()
        self.assertTrue(self.store(self.document()))
        self.assertTrue(Path(second.raw_path).exists())
        self.assertEqual(self.registry.load_document(second.source_id).updated_at, first.updated_at)

    def test_legacy_migration_keeps_raw_file_and_original_date(self):
        raw = self.root / "legacy.txt"
        raw.write_bytes(RECIPE.replace("\n", "\r\n").encode("utf-8"))
        source = "recipes.doc::Овощи"
        self.registry.data[source] = {
            "content_hash": text_hash(RECIPE), "raw_path": str(raw),
            "last_fetched": "2026-09-25T08:00:00",
        }
        original = raw.read_bytes()
        stats = self.process()
        self.assertEqual(stats["migrated"], 1)
        self.assertEqual(raw.read_bytes(), original)
        loaded = Registry(self.registry.registry_path).load_document(source)
        self.assertEqual(loaded.fetched_at, "2026-09-25T08:00:00")
        self.assertEqual(loaded.title, "Овощи")

    def test_corrupted_json_is_reported_without_erasing_previous_corpus(self):
        doc = self.document()
        self.store(doc)
        self.process()
        original = (self.output / "documents.jsonl").read_bytes()
        Path(self.registry.data[doc.source_id]["document_path"]).write_text("{}", encoding="utf-8")
        stats = self.process()
        self.assertEqual(stats["errors"], 1)
        self.assertEqual((self.output / "documents.jsonl").read_bytes(), original)
        report = json.loads((self.output / "report.json").read_text(encoding="utf-8"))
        self.assertFalse(report["published"])

    def test_hash_mismatch_is_not_silently_accepted(self):
        with self.assertRaises(ValueError):
            self.document(content_hash="wrong")

    def test_normalization_preserves_numbers_units_and_meaning(self):
        text = "  ½\u00a0ст. л.; 0.5 ч. л.; уксус 70%; 180 °C; 2–3 часа.Подавать\u200b тёплым.\r\n\r\n\r\n"
        normalized = normalize_text(text)
        for value in ("½ ст. л.", "0.5 ч. л.", "70%", "180 °C", "2–3 часа", ". Подавать"):
            self.assertIn(value, normalized)
        self.assertNotIn("\u200b", normalized)
        self.assertNotIn("\n\n\n", normalized)

    def test_sections_and_raw_provenance_are_preserved(self):
        doc = self.document()
        item = preprocess_document(doc)
        self.assertIn("500 г", item["sections"]["ingredients"])
        self.assertIn("25 минут", item["sections"]["instructions"])
        self.assertEqual(item["sources"][0]["content_hash"], doc.content_hash)
        self.assertFalse(item["quality_flags"])

    def test_web_servings_and_numbered_steps_survive_processing(self):
        doc = RawDocument(
            source_id="https://example.com/recipe", source_type="web", title="Пирог",
            content="Продукты (на 6 порций)\nМука — 150 г\nМасло — 120 г\n1. Просейте муку.\n2. Добавьте масло и перемешайте тесто.",
        )
        item = preprocess_document(doc)
        self.assertIn("на 6 порций", item["content"])
        self.assertIn("1. Просейте муку.", item["sections"]["instructions"])
        self.assertIn("inferred_instructions", item["quality_flags"])

    def test_numbered_ingredients_do_not_become_instructions(self):
        doc = RawDocument(
            source_id="https://example.com/recipe", source_type="web", title="Салат",
            content="Салат\nИнгредиенты\n1. Морковь — 500 г\n2. Масло — 1 ст. л.\nПриготовление\nПеремешать морковь с маслом и подать к столу.",
        )
        item = preprocess_document(doc)
        self.assertIn("1. Морковь", item["sections"]["ingredients"])
        self.assertNotIn("inferred_instructions", item["quality_flags"])

    def test_missing_sections_are_flagged_without_fabricating_them(self):
        doc = self.document(content="Овощи\n" + "Описание блюда без структурированных сведений. " * 3)
        item = preprocess_document(doc)
        self.assertEqual(item["sections"]["ingredients"], "")
        self.assertIn("missing_ingredients", item["quality_flags"])
        self.assertIn("missing_instructions", item["quality_flags"])
        with self.assertRaises(TooShortDocument):
            preprocess_document(self.document(content="Овощи\nПусто."))

    def test_duplicates_keep_all_sources_and_repeated_run_is_unchanged(self):
        self.store(self.document())
        self.store(self.document(source="second.doc::Овощи"))
        first = self.process()
        self.assertEqual((first["saved"], first["duplicates"]), (1, 1))
        self.assertEqual(len(self.read_corpus()[0]["sources"]), 2)
        path = self.output / "documents.jsonl"
        modified = path.stat().st_mtime_ns
        second = self.process()
        self.assertEqual((second["changed"], second["unchanged"]), (0, 1))
        self.assertEqual(path.stat().st_mtime_ns, modified)

    def test_removed_registry_document_disappears_from_next_corpus(self):
        self.store(self.document())
        other = self.document(source="second.doc::Овощи", content=RECIPE + "\nДобавить чеснок.")
        self.store(other)
        self.process()
        del self.registry.data[other.source_id]
        stats = self.process()
        self.assertEqual((stats["saved"], stats["removed"]), (1, 1))

    def test_unregistered_raw_files_are_ignored(self):
        self.store(self.document())
        (self.raw_dir / "orphan.txt").write_text(RECIPE, encoding="utf-8")
        self.assertEqual(self.process()["loaded"], 1)

    def test_duplicate_titles_do_not_overwrite_recipes_and_prune_is_source_scoped(self):
        original_store = self.registry.store
        recipes = [{"title": "Овощи", "content": RECIPE}, {"title": "Овощи", "content": RECIPE + "\nС чесноком."}]
        with patch.object(self.registry, "store", side_effect=lambda doc, *_: original_store(doc, self.raw_dir)):
            first = save_recipes("recipes.doc", "doc", recipes, self.registry)
            self.assertEqual(first.total, 2)
            self.store(self.document(source="other.doc::Овощи"))
            second = save_recipes("recipes.doc", "doc", recipes[:1], self.registry)
        self.assertEqual(second.removed, 1)
        self.assertIn("other.doc::Овощи", self.registry.data)
        self.assertEqual(len(self.registry.data), 2)

    def test_docx_tables_remain_in_recipe_order(self):
        path = self.root / "table.docx"
        doc = Document()
        doc.add_heading("Овощи", level=1)
        doc.add_heading("Состав", level=2)
        cells = doc.add_table(rows=1, cols=2).rows[0].cells
        cells[0].text, cells[1].text = "Морковь", "500 г"
        doc.add_heading("Приготовление", level=2)
        doc.add_paragraph("Запекать морковь в духовке при 180 °C в течение 25 минут.")
        doc.save(path)
        original_store = self.registry.store
        with patch.object(self.registry, "store", side_effect=lambda item: original_store(item, self.raw_dir)):
            result = grab_docx_source(str(path), self.registry)
        content = result.documents[0].content
        self.assertLess(content.index("Морковь | 500 г"), content.index("## Приготовление"))

    def test_card_alternate_copies_are_deduplicated_and_line_breaks_preserved(self):
        doc = Document()
        for lines in (
            ["Овощи", "Морковь — 500 г", "Масло — 1 ст. л."],
            ["Приготовление:", "Перемешать овощи.", "Запекать 25 минут."],
        ) * 2:
            block = OxmlElement("w:txbxContent")
            for line in lines:
                paragraph, run, text = OxmlElement("w:p"), OxmlElement("w:r"), OxmlElement("w:t")
                text.text = line
                run.append(text)
                paragraph.append(run)
                block.append(paragraph)
            doc.element.body.append(block)
        path = self.root / "cards.docx"
        doc.save(path)
        cards = extract_recipe_cards(str(path))
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["ingredients"], "Морковь — 500 г\nМасло — 1 ст. л.")
        self.assertIn("Перемешать овощи.\nЗапекать", cards[0]["instructions"])

    def test_failed_existing_web_source_counts_as_error_and_preserves_registry(self):
        url = "https://example.com/recipe?token=secret"
        self.store(RawDocument(source_id=url, source_type="web", title="Овощи", content=RECIPE))
        old = dict(self.registry.data)
        config = {"web_sources": [url], "doc_sources": [], "docx_sources": []}
        with (
            patch("src.grabber.run_grabber.load_sources", return_value=config),
            patch("src.grabber.run_grabber.Registry", return_value=self.registry),
            patch("src.grabber.web_grabber.fetch_page", side_effect=SourceForbiddenError("HTTP 403: доступ запрещён")),
            self.assertLogs("rag.grabber", level="INFO") as logs,
        ):
            stats = grab()
        self.assertEqual((stats["errors"], stats["unchanged"]), (1, 0))
        self.assertEqual(self.registry.data, old)
        self.assertNotIn("token=secret", " ".join(logs.output))

    def test_web_success_saves_title_origin_and_is_repeatable_without_network(self):
        html = """<html><head><title>Запечённые овощи</title></head><body><main><article>
        <h1>Запечённые овощи</h1><p>Простой рецепт овощей для семейного ужина.</p>
        <h2>Состав</h2><p>Морковь — 500 г. Масло — 1 столовая ложка. Соль по вкусу.</p>
        <h2>Приготовление</h2><p>Очистить морковь и перемешать с маслом.
        Запекать в духовке при 180 градусах в течение 25 минут.</p>
        </article></main></body></html>"""
        response = SimpleNamespace(status_code=200, text=html)
        original_store = self.registry.store
        with (
            patch("src.grabber.web_grabber.requests.get", return_value=response),
            patch.object(self.registry, "store", side_effect=lambda doc: original_store(doc, self.raw_dir)),
        ):
            first = grab_web_source("https://example.com/recipe", self.registry)
            second = grab_web_source("https://example.com/recipe", self.registry)
        self.assertEqual((len(first.documents), second.unchanged), (1, 1))
        doc = self.registry.load_document("https://example.com/recipe")
        self.assertEqual(doc.title, "Запечённые овощи")
        self.assertEqual(doc.extra_metadata["url"], "https://example.com/recipe")
        self.assertIn("500", doc.content)

    def test_console_is_one_line_and_bounded(self):
        record = logging.LogRecord("rag.grabber", logging.ERROR, "", 0, "Ошибка\n" + "x" * 1000, (), None)
        message = CompactFormatter().format(record)
        self.assertNotIn("\n", message)
        self.assertLess(len(message), 210)
        self.assertEqual(source_label("https://example.com/recipe?token=secret"), "example.com/recipe")


if __name__ == "__main__":
    unittest.main()
