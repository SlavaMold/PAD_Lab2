import math
import re
from urllib.parse import urlsplit

import yaml

from src.common.paths import project_path


class GenerationError(Exception):
    """Краткая причина ошибки генерации; технические детали — в DEBUG."""


DEFAULTS = {
    "base_url": "http://127.0.0.1:11434", "model": "qwen3.5:4b", "expected_digest": None,
    "timeout_seconds": 600, "num_ctx": 8192, "num_predict": 768, "num_thread": 4,
    "temperature": 0.2, "top_p": 0.8, "top_k": 20, "repeat_penalty": 1.0,
    "presence_penalty": 0.0, "seed": 42, "think": False, "keep_alive": 0,
    "tokenizer_model": "Qwen/Qwen3.5-4B",
    "tokenizer_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "tokenizer_cache_dir": "models/huggingface", "local_files_only": False,
    "token_margin": 512, "output_dir": "data/generation",
    "verify_grounding": True, "verification_num_predict": 1536,
}


def validate_config(config):
    try:
        url = urlsplit(config["base_url"])
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password
                or url.query or url.fragment or url.path not in {"", "/"}):
            raise ValueError()
        url.port
    except (ValueError, TypeError, AttributeError) as error:
        raise GenerationError("неверный адрес Ollama") from error
    if not isinstance(config["model"], str) or not re.fullmatch(r"[A-Za-z0-9_.:/-]+", config["model"]):
        raise GenerationError("неверное имя модели Ollama")
    if config["model"].endswith(":cloud"):
        raise GenerationError("выберите локальную модель Ollama")
    if config["expected_digest"] is not None and (
            not isinstance(config["expected_digest"], str)
            or not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", config["expected_digest"])):
        raise GenerationError("неверный expected_digest")
    for key in ("num_ctx", "num_predict", "num_thread", "top_k", "token_margin", "timeout_seconds", "verification_num_predict"):
        if type(config[key]) is not int or config[key] < 1:
            raise GenerationError(f"{key} должен быть положительным целым")
    if config["num_ctx"] > 262144 or config["num_predict"] + config["token_margin"] >= config["num_ctx"]:
        raise GenerationError("неверный бюджет контекста и ответа")
    if config["verification_num_predict"] + config["token_margin"] >= config["num_ctx"]:
        raise GenerationError("неверный бюджет проверки ответа")
    if type(config["seed"]) is not int or not 0 <= config["seed"] <= 2147483647:
        raise GenerationError("неверный seed")
    if type(config["keep_alive"]) is not int or not 0 <= config["keep_alive"] <= 3600:
        raise GenerationError("keep_alive должен быть от 0 до 3600 секунд")
    for key, low, high in (("temperature", 0, 2), ("top_p", 0.001, 1),
                           ("repeat_penalty", 0.1, 2), ("presence_penalty", -2, 2)):
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise GenerationError(f"неверный {key}")
    for key in ("think", "local_files_only", "verify_grounding"):
        if type(config[key]) is not bool:
            raise GenerationError(f"{key} должен быть bool")
    for key in ("tokenizer_model", "tokenizer_revision", "tokenizer_cache_dir", "output_dir"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise GenerationError(f"неверный {key}")
    if not re.fullmatch(r"[0-9a-f]{40}", config["tokenizer_revision"]):
        raise GenerationError("токенизатор должен иметь закреплённую ревизию")
    return config


def load_config(path="config/generation.yaml", **overrides):
    with project_path(path).open(encoding="utf-8-sig") as stream:
        settings = yaml.safe_load(stream) or {}
    if not isinstance(settings, dict) or set(settings) - DEFAULTS.keys():
        raise GenerationError("неверные настройки генерации")
    return validate_config({**DEFAULTS, **settings, **{k: v for k, v in overrides.items() if v is not None}})
