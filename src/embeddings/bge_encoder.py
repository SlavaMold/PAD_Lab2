import logging
import os

import numpy as np

from src.common.logging import get_logger
from src.common.paths import project_path
from .config import EmbeddingError

logger = get_logger("embeddings")


def validate_vectors(vectors, count: int, dimension: int, normalized: bool) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float32)
    if values.shape != (count, dimension) or not np.isfinite(values).all():
        raise EmbeddingError("неверная форма или неконечные значения векторов")
    lengths = np.linalg.norm(values, axis=1)
    if np.any(lengths < 1e-8):
        raise EmbeddingError("получен нулевой вектор")
    if normalized and not np.allclose(lengths, 1.0, atol=1e-4):
        raise EmbeddingError("векторы не нормализованы")
    return np.ascontiguousarray(values)


class BGEEncoder:
    def __init__(self, config: dict):
        self.config = config
        self._model = None
        self.device = None
        self._load_error = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        if self._model is not None:
            return self._model
        if self._load_error is not None:
            raise EmbeddingError(str(self._load_error))
        logger.info("BGE-M3 | загрузка модели%s", " из локального кеша" if self.config["local_files_only"] else " (первый запуск может потребовать скачивания)")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        # Обычная HTTP-загрузка не зависит от дополнительного Rust/Xet-клиента.
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_XET_CACHE", str(project_path(self.config["model_cache_dir"]) / ".xet"))
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        try:
            import torch
            from huggingface_hub.utils import disable_progress_bars
            from sentence_transformers import SentenceTransformer
            from transformers.utils import logging as transformer_logging

            disable_progress_bars()
            transformer_logging.set_verbosity_error()
            transformer_logging.disable_progress_bar()
            for name in ("sentence_transformers", "huggingface_hub"):
                logging.getLogger(name).setLevel(logging.ERROR)
            device = self.config["device"]
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda" and not torch.cuda.is_available():
                raise EmbeddingError("CUDA недоступна; выберите device: cpu")
            if device == "cpu":
                torch.set_num_threads(self.config["cpu_threads"])
            model = SentenceTransformer(
                self.config["model_name"], revision=self.config["revision"], device=device,
                cache_folder=str(project_path(self.config["model_cache_dir"])),
                local_files_only=self.config["local_files_only"], trust_remote_code=False,
                prompts={"query": "", "document": ""},
            )
            model.float()
            model.max_seq_length = self.config["max_seq_length"]
            if model.get_embedding_dimension() != self.config["dimension"]:
                raise EmbeddingError("размерность модели отличается от конфигурации")
        except EmbeddingError as error:
            self._load_error = error
            raise
        except ImportError as error:
            logger.debug("Ошибка импорта ML-зависимостей", exc_info=True)
            self._load_error = EmbeddingError("установите зависимости из requirements-embeddings.txt")
            raise self._load_error from error
        except Exception as error:
            logger.debug("Ошибка загрузки BGE-M3", exc_info=True)
            self._load_error = EmbeddingError("не удалось загрузить BGE-M3; проверьте сеть или кеш модели")
            raise self._load_error from error
        self._model, self.device = model, device
        logger.info("BGE-M3 | готова | устройство: %s | размерность: %d", device, self.config["dimension"])
        return model

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise EmbeddingError("пустой текст для векторизации")
        model = self._load()
        try:
            tokens = model.tokenizer(texts, truncation=False, padding=False, add_special_tokens=True, verbose=False)
            longest = max(map(len, tokens["input_ids"]))
            if longest > self.config["max_seq_length"]:
                raise EmbeddingError(f"текст: {longest} токенов, лимит {self.config['max_seq_length']}; повторите chunking")
            values = model.encode(
                texts, batch_size=self.config["batch_size"], normalize_embeddings=self.config["normalize_embeddings"],
                convert_to_numpy=True, precision="float32", show_progress_bar=False, prompt="",
            )
            return validate_vectors(values, len(texts), self.config["dimension"], self.config["normalize_embeddings"])
        except EmbeddingError:
            raise
        except Exception as error:
            logger.debug("Ошибка кодирования BGE-M3", exc_info=True)
            raise EmbeddingError("ошибка векторизации; подробности в logs/pipeline.log") from error

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_texts([query])[0]
