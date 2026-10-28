import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.common.documents import text_hash
from src.evaluation.dataset import EvaluationError, load_questions, read_corpus, relevant_ids, validate_chunks
from src.evaluation.metrics import covered, metrics
from src.evaluation.run_experiments import run, summarize


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.question = {"answerable": True, "evidence": [
            {"document_id": "d", "start": 0, "end": 5}, {"document_id": "d", "start": 10, "end": 15}]}
        self.hits = [{"payload": {"chunk_id": f"c{i}", "document_id": "d", "start_char": a, "end_char": b}}
                     for i, (a, b) in enumerate(((0, 3), (3, 5), (10, 15)))]

    def test_partial_overlaps_union_into_complete_evidence_and_gaps_do_not(self):
        self.assertTrue(covered(self.question["evidence"][0], self.hits[:2]))
        partial = copy.deepcopy(self.hits[:2])
        partial[1]["payload"]["start_char"] = 4
        self.assertFalse(covered(self.question["evidence"][0], partial))

    def test_metrics_use_requested_k_and_do_not_double_count_duplicates(self):
        result = metrics(self.question, [self.hits[0], self.hits[0], self.hits[1]], {"c0", "c1", "c2"}, 5)
        self.assertAlmostEqual(result["precision"], 2 / 5)
        self.assertAlmostEqual(result["recall"], 2 / 3)
        self.assertEqual(result["evidence_coverage"], 0.5)
        self.assertEqual(result["all_evidence"], 0)
        self.assertEqual(result["mrr"], 1)

    def test_unanswerable_questions_do_not_get_fake_positive_scores(self):
        result = metrics({"answerable": False}, [], set(), 3)
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["precision"])
        self.assertEqual(result["empty_rate"], 1)
        with self.assertRaises(ValueError):
            metrics(self.question, [], set(), 3)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.doc = {"document_id": "d", "content": "Нужный факт о моркови. " + "Продолжение рецепта. " * 5}
        self.doc["content_hash"] = text_hash(self.doc["content"])
        self.corpus = self.root / "corpus.jsonl"
        self.corpus.write_text(json.dumps(self.doc, ensure_ascii=False) + "\n", encoding="utf-8")
        self.chunk = {"document_id": "d", "document_content_hash": self.doc["content_hash"],
                      "chunk_id": "c", "content": self.doc["content"], "content_hash": self.doc["content_hash"],
                      "start_char": 0, "end_char": len(self.doc["content"]), "source_type": "doc"}
        quote = "Нужный факт"
        positive = {"id": "q1", "query": "Как приготовить морковь?", "answerable": True, "split": "dev",
                    "evidence": [{"document_id": "d", "document_content_hash": self.doc["content_hash"],
                                  "start": 0, "end": len(quote), "text": quote}]}
        negative = {"id": "q2", "query": "Как настроить роутер?", "answerable": False, "split": "test", "evidence": []}
        self.dataset = {"schema_version": 1, "questions": [positive, negative]}
        self.questions_path = self.root / "questions.json"
        self.questions_path.write_text(json.dumps(self.dataset), encoding="utf-8")
        settings = {"questions_path": str(self.questions_path), "corpus_path": str(self.corpus),
                    "output_dir": str(self.root / "output"), "profiles": [{"method": "fixed_size", "parameters": {"chunk_size": 800}}],
                    "ks": [1, 2], "thresholds": [0, 0.5], "filter_context_k": 1, "repeats": 2,
                    "warmups": 1, "seed": 42, "exact_search": True, "with_reranker": True}
        self.config = self.root / "evaluation.yaml"
        self.config.write_text(json.dumps(settings), encoding="utf-8")
        self.filter_config = self.root / "retrieval.yaml"
        self.filter_config.write_text("{}", encoding="utf-8")

    def test_dataset_detects_changed_source_and_invalid_offsets(self):
        docs = read_corpus(self.corpus)
        loaded = load_questions(self.questions_path, docs)
        self.assertEqual(len(loaded["questions"]), 2)
        validate_chunks([self.chunk], docs)
        self.assertEqual(relevant_ids(loaded["questions"][0], [self.chunk]), {"c"})
        changed = {**self.chunk, "start_char": 1}
        with self.assertRaises(EvaluationError):
            validate_chunks([changed], docs)
        docs["d"]["content_hash"] = "changed"
        with self.assertRaises(EvaluationError):
            load_questions(self.questions_path, docs)

    def test_duplicate_question_ids_and_missing_evidence_are_rejected(self):
        for mutate in (lambda d: d["questions"].append(copy.deepcopy(d["questions"][0])),
                       lambda d: d["questions"][0].update(evidence=[])):
            value = copy.deepcopy(self.dataset)
            mutate(value)
            self.questions_path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(EvaluationError):
                load_questions(self.questions_path, {"d": self.doc})

    def fake_session(self):
        chunk = self.chunk

        class Session:
            def __init__(self):
                self.encode_calls = 0
                self.search_calls = []

            def chunks(self, *args):
                return [chunk]

            def profile(self, *args):
                return {"collection": "pinned_snapshot", "alias": "logical", "metadata": {"signature": "snapshot_hash"}}

            def encode_query(self, query):
                self.encode_calls += 1
                return np.array([1.0, 0])

            def search(self, query, *, method, parameters, top_k, vector, exact=True):
                self.search_calls.append(top_k)
                return {"hits": [{"id": "id", "score": 0.8 if "морковь" in query else 0.2,
                                  "retrieval_rank": 1, "payload": copy.deepcopy(chunk)}], "search_seconds": top_k * 0.001}

        return Session()

    def fake_reranker(self):
        class Reranker:
            def spec(self):
                return {"model_name": "test_reranker"}

            def rerank(self, query, hits, log=True):
                return [{**h, "rerank_score": 5.0} for h in hits], {"seconds": 0.01}
        return Reranker()

    def test_experiment_writes_real_per_query_rows_qrels_csv_and_split_summary(self):
        session = self.fake_session()
        with self.assertLogs("rag.evaluation"):
            result = run(self.config, retrieval_config_path=self.filter_config,
                         session=session, reranker=self.fake_reranker())
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["rows"], 12)  # 2 вопроса × (2 dense + 2 rerank + 2 thresholds).
        self.assertEqual(session.encode_calls, 2)
        folder = Path(result["path"])
        for name in ("report.json", "report.md", "qrels.json", "per_query.jsonl", "summary.csv"):
            self.assertTrue((folder / name).exists(), name)
        summary = result["summary"]
        record = next(r for r in summary if r["mode"] == "dense" and r["split"] == "dev" and r["k"] == 2)
        self.assertEqual(record["search_median_ms"], 2)
        self.assertEqual(record["precision"], 0.5)
        self.assertEqual(record["recall"], 1)
        negative = next(r for r in summary if r["mode"] == "filters" and r["split"] == "test" and r["threshold"] == 0.5)
        self.assertEqual(negative["empty_rate"], 1)
        self.assertIsNone(negative["recall"])

    def test_failed_profile_is_saved_as_error_and_does_not_report_success(self):
        session = self.fake_session()
        session.search = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("database unavailable"))
        with self.assertLogs("rag.evaluation"):
            result = run(self.config, retrieval_config_path=self.filter_config,
                         session=session, no_rerank=True)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["rows"], 0)
        report = json.loads((Path(result["path"]) / "report.json").read_text())
        self.assertEqual(len(report["errors"]), 1)

    def test_no_rerank_disables_even_injected_reranker(self):
        class ForbiddenReranker:
            def spec(self):
                raise AssertionError("disabled reranker must not be used")
        with self.assertLogs("rag.evaluation"):
            result = run(self.config, retrieval_config_path=self.filter_config,
                         session=self.fake_session(), reranker=ForbiddenReranker(), no_rerank=True)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["rows"], 8)
        self.assertFalse(any(row["mode"] == "rerank" for row in result["summary"]))


if __name__ == "__main__":
    unittest.main()
