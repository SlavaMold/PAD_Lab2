import copy
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from qdrant_client import QdrantClient, models

from src.common.documents import text_hash
from src.common.paths import PROJECT_ROOT
from src.embeddings.config import DEFAULTS as EMBEDDING_DEFAULTS, encoder_spec, fingerprint
from src.retriever.config import DEFAULTS, RetrievalError, validate_config
from src.retriever.filters import filter_candidates, select_context
from src.retriever.run_retrieval import run
from src.retriever.session import RetrieverSession
from src.reranking.cross_encoder import CrossEncoderReranker, RerankingError
from src.vectorstore.config import DEFAULTS as STORE_DEFAULTS, OWNER
from src.vectorstore.indexer import collection_alias


def hit(index, doc="doc-1", text=None, score=0.8):
    text = text if text is not None else f"Фрагмент номер {index}. " * 5
    return {"id": str(index), "score": score, "retrieval_rank": index + 1,
            "payload": {"chunk_id": f"chunk-{index}", "document_id": doc, "content": text,
                        "title": "Рецепт", "source": "recipes.doc", "source_type": "doc", "sources": [],
                        "start_char": 0, "end_char": len(text), "content_hash": text_hash(text)}}


class FilterTests(unittest.TestCase):
    def test_prefilter_threshold_length_dedup_metadata_and_source_preservation(self):
        a = hit(0)
        b = hit(1, text=a["payload"]["content"])
        b["payload"]["sources"] = [{"source": "duplicate.doc"}]
        inputs = [a, b, hit(2, score=0.1), hit(3, text="tiny"), hit(4, doc="other")]
        original = copy.deepcopy(inputs)
        config = {**DEFAULTS, "document_ids": ["doc-1"]}
        result, stats = filter_candidates(inputs, config)
        self.assertEqual(len(result), 1)
        self.assertEqual(stats, {"similarity": 1, "short": 1, "duplicate": 1, "metadata": 1})
        self.assertEqual(result[0]["payload"]["sources"], [{"source": "duplicate.doc"}])
        self.assertEqual(inputs, original)

    def test_distinct_recipes_with_same_text_are_not_merged(self):
        a = hit(0)
        result, _ = filter_candidates([a, hit(1, doc="other", text=a["payload"]["content"])], DEFAULTS)
        self.assertEqual(len(result), 2)

    def test_selection_respects_document_limits_budget_and_entire_chunks(self):
        inputs = [hit(0), hit(1), hit(2), hit(3, doc="doc-2"), hit(4, doc="doc-3")]
        cfg = {**DEFAULTS, "rerank": False, "max_documents": 2, "max_chunks_per_document": 1}
        result, context, stats = select_context(inputs, cfg)
        self.assertEqual([h["id"] for h in result], ["0", "3"])
        self.assertEqual(stats["per_document"], 2)
        self.assertEqual(stats["document_limit"], 1)
        self.assertIn(inputs[0]["payload"]["content"], context)
        result, context, stats = select_context(inputs, {**cfg, "max_context_chars": 10})
        self.assertEqual((result, context), ([], ""))
        self.assertEqual(stats["budget"], 5)

    def test_reranker_score_is_distinct_from_cosine_and_missing_score_is_error(self):
        with self.assertRaises(RetrievalError):
            select_context([hit(0)], DEFAULTS)
        h = {**hit(0), "rerank_score": -3.0}
        result, _, stats = select_context([h], {**DEFAULTS, "rerank_threshold": -2.0})
        self.assertEqual(result, [])
        self.assertEqual(stats["rerank_threshold"], 1)
        self.assertEqual(h["score"], 0.8)

    def test_invalid_limits_and_nan_threshold_are_rejected(self):
        for override in ({"candidate_k": True}, {"context_k": 21}, {"max_context_chars": 0},
                         {"similarity_threshold": float("nan")}, {"source_types": ["pdf"]}):
            with self.subTest(override=override), self.assertRaises(RetrievalError):
                validate_config({**DEFAULTS, **override})


class CharacterTokenizer:
    is_fast = True

    def encode(self, text, add_special_tokens=False):
        return list(range(len(text)))

    def num_special_tokens_to_add(self, pair=True):
        return 4

    def __call__(self, text, pair=None, add_special_tokens=True, return_offsets_mapping=False, **kwargs):
        if return_offsets_mapping:
            return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}
        return {"input_ids": list(range(len(text) + len(pair or "") + (4 if add_special_tokens else 0)))}


class RerankerTests(unittest.TestCase):
    def setUp(self):
        self.reranker = CrossEncoderReranker({"max_length": 64, "window_overlap": 8, "batch_size": 2})
        model = Mock()
        model.tokenizer = CharacterTokenizer()
        model.predict.side_effect = lambda pairs, **kwargs: np.array([5.0 if "TARGET" in text else -2.0 for _, text in pairs])
        self.reranker._model = model

    def test_long_chunks_score_tail_windows_without_losing_original_text_or_dense_score(self):
        inputs = [hit(0, text="other passage"), hit(1, text="a" * 210 + "TARGET")]
        result, stats = self.reranker.rerank("ask", inputs, log=False)
        self.assertEqual(result[0]["id"], "1")
        self.assertEqual(result[0]["rerank_score"], 5)
        self.assertEqual(result[0]["score"], 0.8)
        self.assertEqual(result[0]["payload"]["content"], inputs[1]["payload"]["content"])
        self.assertGreater(stats["windows"], 2)
        for call in self.reranker._model.predict.call_args_list:
            self.assertTrue(all(len(q) + len(text) + 4 <= 64 for q, text in call.args[0]))

    def test_empty_candidates_do_not_load_model_and_long_query_fails(self):
        cold = CrossEncoderReranker({})
        self.assertEqual(cold.rerank("ask", [])[0], [])
        self.assertIsNone(cold._model)
        with self.assertRaises(RerankingError):
            self.reranker.rerank("x" * 60, [hit(0)], log=False)

    def test_nonfinite_predictions_and_wrong_count_are_rejected(self):
        for values in (np.array([np.nan]), np.array([])):
            self.reranker._model.predict.side_effect = None
            self.reranker._model.predict.return_value = values
            with self.assertRaises(RerankingError):
                self.reranker.rerank("ask", [hit(0, text="short")], log=False)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)
        self.store = {**STORE_DEFAULTS, "mode": "local", "collection_prefix": "retrieval_tests"}
        self.spec = encoder_spec(EMBEDDING_DEFAULTS)
        self.fp = fingerprint(self.spec)
        self.alias = collection_alias(self.store, "fixed_size", {"chunk_size": 800})
        metadata = {"owner": OWNER, "collection_prefix": self.store["collection_prefix"], "schema_version": 1,
                    "model": self.spec, "model_fingerprint": self.fp, "method": "fixed_size", "parameters": {"chunk_size": 800}}
        self.client.create_collection("snapshot_one", vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE), metadata=metadata)
        points = []
        for index in range(3):
            payload = {**hit(index, doc=f"doc-{index}")["payload"], "model_fingerprint": self.fp}
            points.append(models.PointStruct(id=index, vector=np.eye(3, 1024, dtype=np.float32)[index].tolist(), payload=payload))
        self.client.upsert("snapshot_one", points=points)
        self.client.update_collection_aliases(change_aliases_operations=[models.CreateAliasOperation(create_alias=models.CreateAlias(alias_name=self.alias, collection_name="snapshot_one"))])

        @contextmanager
        def connection(config):
            yield self.client

        for target, value in (("src.retriever.session.store_config", self.store),
                              ("src.retriever.session.embedding_config", EMBEDDING_DEFAULTS)):
            patcher = patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch("src.retriever.session.open_client", connection)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.encoder = Mock()
        self.encoder.encode_query.return_value = np.eye(1, 1024, dtype=np.float32)[0]

    def test_session_uses_qdrant_exact_search_filters_and_shared_encoder(self):
        with RetrieverSession(encoder=self.encoder) as session:
            vector = session.encode_query("ask")
            result = session.search("ask", method="fixed_size", parameters={"chunk_size": 800}, vector=vector, top_k=3)
            self.assertEqual(result["hits"][0]["payload"]["chunk_id"], "chunk-0")
            result = session.search("ask", method="fixed_size", parameters={"chunk_size": 800}, vector=vector,
                                    top_k=3, document_ids=["doc-2"])
            self.assertEqual(len(result["hits"]), 1)
            self.assertEqual(result["hits"][0]["payload"]["document_id"], "doc-2")
            self.assertEqual(len(session.chunks("fixed_size", {"chunk_size": 800})), 3)
        self.encoder.encode_query.assert_called_once()

    def test_missing_strategy_is_rejected_before_query_encoding(self):
        with RetrieverSession(encoder=self.encoder) as session, self.assertRaises(RetrievalError):
            session.search("ask", method="sections", parameters={})
        self.encoder.encode_query.assert_not_called()

    def test_complete_pipeline_saves_context_and_can_disable_reranker(self):
        cfg = self.root / "retrieval.yaml"
        cfg.write_text(json.dumps({"output_dir": str(self.root / "outputs"), "similarity_threshold": 0.5}), encoding="utf-8")
        with RetrieverSession(encoder=self.encoder) as session, self.assertLogs("rag.retriever"):
            result = run("ask", cfg, session=session, no_rerank=True)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(len(result["hits"]), 1)
        saved = json.loads((self.root / "outputs/retrieval_result.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["context"], (self.root / "outputs/context.txt").read_text(encoding="utf-8"))
        self.assertEqual(saved["collection"], "snapshot_one")


class PipelineRoutingTests(unittest.TestCase):
    def test_retrieval_only_skips_grabber_and_propagates_settings(self):
        from src.run_pipeline import main
        with patch("sys.argv", ["run_pipeline.py", "--retrieval-only", "--query", "ask", "--no-rerank"]), \
                patch("src.retriever.run_retrieval.run", return_value={"errors": 0}) as retrieve, \
                patch("src.grabber.run_grabber.run") as grab, self.assertLogs("rag.pipeline"):
            self.assertEqual(main(), 0)
        self.assertEqual(retrieve.call_args.args[0], "ask")
        self.assertTrue(retrieve.call_args.kwargs["no_rerank"])
        grab.assert_not_called()

    def test_evaluation_failure_returns_nonzero(self):
        from src.run_pipeline import main
        with patch("sys.argv", ["run_pipeline.py", "--evaluate-only"]), \
                patch("src.evaluation.run_experiments.run", return_value={"errors": 1}), self.assertLogs("rag.pipeline"):
            self.assertEqual(main(), 1)

    def test_pipeline_uses_parameters_chosen_in_chunking_menu(self):
        from src.run_pipeline import main
        selected = {"method": "fixed_size", "parameters": {"chunk_size": 600}, "path": "data/chunked/fixed_size/chars_600/chunks.jsonl"}
        with patch("sys.argv", ["run_pipeline.py", "--skip-grabber", "--query", "ask", "--skip-generation"]), \
                patch("src.preprocessing.run_preprocessing.run", return_value={"errors": 0}), \
                patch("src.preprocessing.run_preprocessing.load_config", return_value={"output_dir": "data/processed"}), \
                patch("src.chinking.run_chunking.run", return_value={"errors": 0, "methods": 1, "results": [selected]}), \
                patch("src.embeddings.run_embeddings.run", return_value={"errors": 0, "results": []}), \
                patch("src.retriever.run_retrieval.run", return_value={"errors": 0}) as retrieve, self.assertLogs("rag.pipeline"):
            self.assertEqual(main(), 0)
        self.assertEqual(retrieve.call_args.kwargs["method"], "fixed_size")
        self.assertEqual(retrieve.call_args.kwargs["parameters"], {"chunk_size": 600})

    def test_direct_scripts_are_launchable(self):
        for folder, script in (("retriever", "run_retrieval.py"), ("evaluation", "run_experiments.py")):
            result = subprocess.run([sys.executable, script, "--help"], cwd=PROJECT_ROOT / "src" / folder,
                                    capture_output=True, text=True, encoding="utf-8", timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
