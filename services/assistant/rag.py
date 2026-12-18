"""Adapter around the tested lab1 RAG. No LLM calls in other services."""
import json
from contextlib import ExitStack
from pathlib import Path

from src.common.documents import text_hash, utc_now
from src.common.storage import write_text_atomic


def index_documents(recipes):
    from src.chinking.run_chunking import run as chunk
    from src.embeddings.run_embeddings import run as embed
    from src.vectorstore.run_indexing import run as index
    docs = []
    for row in recipes:
        data = row["data"]
        doc = dict(data.get("provenance", {}))
        doc.update(schema_version=1, document_id=data["id"], title=data["title"], content=data["content"],
                   content_hash=text_hash(data["content"]), source_id=data["id"], source=data["source"],
                   source_type=data["source_type"] if data["source_type"] != "manual" else "docx",
                   updated_at=utc_now(), fetched_at=doc.get("fetched_at", utc_now()),
                   extra_metadata={**doc.get("extra_metadata", {}), "recipe_version": data["version"],
                                   "original_source_type": data["source_type"]})
        docs.append(doc)
    path = Path("data/processed/documents.jsonl")
    write_text_atomic(path, "".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs))
    if not docs:
        # No query may use the previous index while corpus is empty.
        return 0
    for stage in (lambda: chunk(method="overlap"), lambda: embed(method="overlap"), lambda: index(method="overlap")):
        result = stage()
        if result.get("errors", 0):
            raise RuntimeError("Индексация завершилась с ошибками; прежний индекс не используется")
    return len(docs)


class RagAdapter:
    def __init__(self):
        self.stack = ExitStack()
        from src.observability.langfuse import LangfuseMonitor
        self.monitor = LangfuseMonitor()
        self.session = self.reranker = self.counter = self.client = None

    def close(self):
        self.stack.close()
        self.monitor.close()

    def answer(self, query, context_k, request_id):
        from src.common.progress import observing, stage
        from src.retriever.run_retrieval import run as retrieve
        from src.retriever.session import RetrieverSession
        from src.reranking.cross_encoder import CrossEncoderReranker, load_config as reranking_config
        from src.generation.run_generation import run as generate
        from src.generation.config import load_config as generation_config
        from src.generation.client import OllamaClient
        from src.generation.prompt import QwenTokenCounter, source_text
        # Cache models across requests. Physical collection is resolved afresh after reindex.
        if self.session is None:
            self.session = self.stack.enter_context(RetrieverSession())
            self.reranker = CrossEncoderReranker(reranking_config())
            config = generation_config()
            self.client = self.stack.enter_context(OllamaClient(config))
            self.counter = QwenTokenCounter(config)
        self.session.profiles.clear()
        observer = self.monitor.observer(lambda event: None)
        with observing(observer), stage("rag-request", input=query,
                                       metadata={"request_id": request_id, "method": "overlap", "context_k": context_k}) as root:
            found = retrieve(query, method="overlap", parameters={"chunk_size": 800, "chunk_overlap": 150},
                             context_k=context_k, session=self.session, reranker=self.reranker, persist_result=False)
            report = generate(query, retrieval_result=found, client=self.client, token_counter=self.counter,
                              persist_result=False)
            if report.get("errors", 0):
                raise RuntimeError("Генерация завершилась с ошибкой")
            root.update(output=report["answer"], metadata={"status": report["status"], **found["stats"]})
        observer.flush()
        return {"answer": report["answer"], "status": report["status"], "stats": report["stats"],
                "trace_url": observer.trace_url, "langfuse": self.monitor.public_status(),
                "sources": [{"number": s["number"], "title": s["title"], "text": source_text(s)}
                            for s in report["sources"] if s["number"] in report["cited_sources"]]}
