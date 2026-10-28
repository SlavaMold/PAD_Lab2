import copy
import logging
import os
import re
from time import perf_counter

import numpy as np
import yaml

from src.common.paths import project_path
from src.common.logging import get_logger

logger = get_logger("reranking")
MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REVISION = "1427fd652930e4ba29e8149678df786c240d8825"


class RerankingError(Exception):
    """Короткая причина ошибки reranker."""


def load_config(path="config/reranking.yaml", *, local_files_only=None):
    with project_path(path).open(encoding="utf-8-sig") as stream:
        settings = yaml.safe_load(stream) or {}
    if not isinstance(settings, dict):
        raise RerankingError("ожидается объект настроек reranker")
    config = {"model_name": MODEL, "revision": REVISION, "device": "cpu", "cpu_threads": 4,
              "batch_size": 8, "max_length": 512, "window_overlap": 48,
              "model_cache_dir": "models/huggingface", "local_files_only": False, **settings}
    if local_files_only is not None:
        config["local_files_only"] = local_files_only
    if config["model_name"] != MODEL or not isinstance(config["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", config["revision"]):
        raise RerankingError("неверные модель или revision reranker")
    for key in ("cpu_threads", "batch_size", "max_length"):
        if type(config[key]) is not int or config[key] < 1:
            raise RerankingError(f"неверный {key}")
    if (not 64 <= config["max_length"] <= 512 or type(config["window_overlap"]) is not int
            or not 0 <= config["window_overlap"] < config["max_length"] // 2):
        raise RerankingError("неверные длина окна или overlap reranker")
    if config["device"] not in {"cpu", "cuda", "auto"} or type(config["local_files_only"]) is not bool:
        raise RerankingError("неверные device или local_files_only")
    if not isinstance(config["model_cache_dir"], str) or not config["model_cache_dir"].strip():
        raise RerankingError("неверный каталог кеша reranker")
    return config


class CrossEncoderReranker:
    def __init__(self, config=None):
        self.config = load_config() if config is None else config
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        logger.info("MiniLM reranker | загрузка модели")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        try:
            import torch
            from sentence_transformers import CrossEncoder
            from transformers.utils import logging as transformer_logging
            from huggingface_hub.utils import disable_progress_bars

            disable_progress_bars()
            transformer_logging.set_verbosity_error()
            transformer_logging.disable_progress_bar()
            for name in ("sentence_transformers", "huggingface_hub"):
                logging.getLogger(name).setLevel(logging.ERROR)
            device = self.config["device"]
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda" and not torch.cuda.is_available():
                raise RerankingError("CUDA недоступна; выберите cpu")
            if device == "cpu":
                torch.set_num_threads(self.config["cpu_threads"])
            model = CrossEncoder(self.config["model_name"], revision=self.config["revision"], device=device,
                                 cache_folder=str(project_path(self.config["model_cache_dir"])),
                                 local_files_only=self.config["local_files_only"], trust_remote_code=False,
                                 max_length=self.config["max_length"], activation_fn=torch.nn.Identity())
            if not model.tokenizer.is_fast:
                raise RerankingError("для окон требуется fast tokenizer")
            self._model = model
        except RerankingError:
            raise
        except Exception as error:
            logger.debug("Ошибка загрузки reranker", exc_info=True)
            raise RerankingError("не удалось загрузить reranker; проверьте сеть, зависимости и кеш") from error
        logger.info("MiniLM reranker | готов | устройство: %s", device)
        return self._model

    def spec(self):
        from importlib.metadata import version
        return {**{key: self.config[key] for key in ("model_name", "revision", "max_length", "window_overlap")},
                "activation": "identity", "aggregation": "max_window_logit", "sentence_transformers": version("sentence-transformers")}

    def windows(self, query, text):
        model = self._load()
        tokenizer = model.tokenizer
        query_length = len(tokenizer.encode(query, add_special_tokens=False))
        budget = self.config["max_length"] - query_length - tokenizer.num_special_tokens_to_add(pair=True)
        if budget < 32:
            raise RerankingError("вопрос слишком длинный для reranker")
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded["offset_mapping"]
        if not offsets:
            raise RerankingError("пустой текст для reranker")
        overlap = min(self.config["window_overlap"], budget // 2)
        result, start = [], 0
        while start < len(offsets):
            end = min(start + budget, len(offsets))
            while end > start:
                left, right = offsets[start][0], offsets[end - 1][1]
                passage = text[left:right]
                length = len(tokenizer(query, passage, truncation=False)["input_ids"])
                if length <= self.config["max_length"]:
                    break
                end -= 1
            if end == start:
                raise RerankingError("не удалось построить окно reranker")
            result.append((passage, left, right))
            if end == len(offsets):
                break
            start = max(start + 1, end - overlap)
        return result

    def rerank(self, query, hits, *, log=True):
        if not isinstance(query, str) or not query.strip():
            raise RerankingError("пустой вопрос для reranker")
        if not hits:
            return [], {"seconds": 0.0, "windows": 0, "candidates": 0}
        started = perf_counter()
        model = self._load()
        pairs, mapping = [], []
        for index, hit in enumerate(hits):
            # Название помогает различать короткие фрагменты разных рецептов.
            title = hit["payload"].get("title", "")
            text = hit["payload"]["content"]
            for passage, left, right in self.windows(query, f"{title}\n{text}"):
                pairs.append((query, passage))
                mapping.append((index, left, right))
        values = []
        try:
            for start in range(0, len(pairs), self.config["batch_size"]):
                batch = model.predict(pairs[start:start + self.config["batch_size"]],
                                      batch_size=self.config["batch_size"], show_progress_bar=False,
                                      convert_to_numpy=True)
                values.extend(np.asarray(batch).reshape(-1).tolist())
        except Exception as error:
            raise RerankingError("ошибка вычисления reranker") from error
        if len(values) != len(mapping) or not np.isfinite(values).all():
            raise RerankingError("неверные оценки reranker")
        result = copy.deepcopy(hits)
        for hit in result:
            hit["rerank_score"] = -float("inf")
        for (index, left, right), value in zip(mapping, values):
            if value > result[index]["rerank_score"]:
                result[index]["rerank_score"] = float(value)
                result[index]["rerank_window"] = {"start": left, "end": right, "text_basis": "title_newline_content"}
        result.sort(key=lambda hit: (-hit["rerank_score"], hit.get("retrieval_rank", 0)))
        stats = {"seconds": perf_counter() - started, "windows": len(mapping), "candidates": len(hits)}
        if log:
            logger.info("Кандидатов: %d | окон: %d | %.2f с", len(hits), len(mapping), stats["seconds"])
        return result, stats
