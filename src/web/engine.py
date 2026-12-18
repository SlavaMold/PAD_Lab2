"""Повторно использует существующий RAG, загружая модели один раз на сервер."""
import subprocess
import time
from contextlib import ExitStack

import yaml

from src.chinking.config import effective_parameters
from src.common.logging import source_label
from src.common.paths import PROJECT_ROOT, project_path
from src.generation.client import OllamaClient
from src.generation.config import GenerationError, load_config as generation_config
from src.generation.prompt import QwenTokenCounter, source_text
from src.generation.run_generation import run as generate
from src.retriever.config import load_config as retrieval_config
from src.retriever.run_retrieval import run as retrieve
from src.retriever.session import RetrieverSession
from src.reranking.cross_encoder import CrossEncoderReranker, load_config as reranking_config
from src.vectorstore.config import VectorStoreError


class WebError(Exception):
    pass


def wait_for_service(action, enabled):
    """Новый контейнер может быть running до готовности своего HTTP API."""
    deadline = time.monotonic() + 30
    while True:
        try:
            return action()
        except (VectorStoreError, GenerationError) as error:
            if not enabled or not any(word in str(error) for word in ("недоступен", "недоступна")) or time.monotonic() >= deadline:
                raise
            time.sleep(1)


def load_config(path="config/web.yaml", *, port=None, start_services=None):
    with project_path(path).open(encoding="utf-8-sig") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise WebError("неверная конфигурация web")
    if port is not None:
        config["port"] = port
    if start_services is not None:
        config["start_services"] = start_services
    limits = {"port": (1024, 65535), "session_ttl_seconds": (30, 3600), "max_sessions": (1, 32),
              "max_pending_requests": (1, 16), "max_query_chars": (1, 4000)}
    for key, (low, high) in limits.items():
        if type(config.get(key)) is not int or not low <= config[key] <= high:
            raise WebError(f"неверный параметр web: {key}")
    for key in ("local_files_only", "start_services"):
        if type(config.get(key)) is not bool:
            raise WebError(f"неверный параметр web: {key}")
    for key in ("retrieval_config", "vectorstore_config", "embeddings_config", "reranking_config", "generation_config"):
        if not isinstance(config.get(key), str) or not project_path(config[key]).is_file():
            raise WebError(f"не найден параметр web: {key}")
    config["parameters"] = effective_parameters(config.get("method"), config)
    return config


class RagEngine:
    def __init__(self, config):
        self.config, self.stack = config, ExitStack()

    def initialize(self, progress):
        c = self.config
        if c["start_services"]:
            progress("Запуск Qdrant и Ollama")
            try:
                subprocess.run(["docker", "compose", "--project-directory", str(PROJECT_ROOT),
                                "--file", str(PROJECT_ROOT / "compose.yaml"), "--profile", "llm", "up", "-d", "qdrant", "ollama"],
                               check=True, capture_output=True, timeout=120,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except (OSError, subprocess.SubprocessError) as error:
                raise WebError("не удалось запустить сервисы; проверьте Docker Desktop") from error
        progress("Проверка базы рецептов")
        self.session = wait_for_service(lambda: self.stack.enter_context(
            RetrieverSession(c["vectorstore_config"], c["embeddings_config"], local_files_only=c["local_files_only"])), c["start_services"])
        profile = self.session.profile(c["method"], c["parameters"])
        count = self.session.client.count(profile["collection"], exact=True).count
        if not count:
            raise WebError("база пуста; сначала запустите подготовку данных из README")
        progress(f"База готова · фрагментов: {count}")
        gc = generation_config(c["generation_config"], local_files_only=c["local_files_only"])
        if not gc["verify_grounding"]:
            raise WebError("для веб-чата включите verify_grounding в generation.yaml")
        self.client = self.stack.enter_context(OllamaClient(gc))
        wait_for_service(self.client.model_info, c["start_services"])
        progress("Загрузка BGE-M3")
        self.session.encode_query("кулинарный рецепт")
        rc = retrieval_config(c["retrieval_config"])
        self.reranker = None
        if rc["rerank"]:
            progress("Загрузка MiniLM reranker")
            self.reranker = CrossEncoderReranker(reranking_config(c["reranking_config"], local_files_only=c["local_files_only"]))
            self.reranker._load()
        progress("Подготовка токенизатора Qwen3.5")
        self.counter = QwenTokenCounter(gc)
        progress("Система готова к вопросам")

    def answer(self, query):
        c = self.config
        found = retrieve(query, c["retrieval_config"], method=c["method"], parameters=c["parameters"],
                         session=self.session, reranker=self.reranker, persist_result=False,
                         local_files_only=c["local_files_only"])
        report = generate(query, c["generation_config"], retrieval_result=found, client=self.client,
                          token_counter=self.counter, persist_result=False, local_files_only=c["local_files_only"])
        # В браузер уходит только итог после guardrail; черновик и служебные prompts не выдаём.
        return {"answer": report["answer"], "status": report["status"], "stats": report["stats"],
                "refusal_reason": report.get("refusal_reason"),
                "sources": [{"number": s["number"], "title": s["title"], "label": source_label(s["source"]),
                             "text": source_text(s)} for s in report["sources"] if s["number"] in report["cited_sources"]],
                "retrieval": {key: found["stats"][key] for key in ("retrieved", "after_prefilter", "selected")}}

    def close(self):
        self.stack.close()
