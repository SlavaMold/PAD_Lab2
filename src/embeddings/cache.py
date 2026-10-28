from pathlib import Path

import numpy as np

from src.common.documents import text_hash
from .bge_encoder import validate_vectors
from .config import EmbeddingError
from .storage import write_array_atomic


class VectorCache:
    def __init__(self, root: Path, model_fingerprint: str, config: dict):
        self.root = root / model_fingerprint
        self.config = config
        self.corrupt = 0

    def get(self, text: str) -> np.ndarray | None:
        path = self.root / f"{text_hash(text)}.npy"
        if not path.exists():
            return None
        try:
            value = np.load(path, allow_pickle=False)
            if value.dtype != np.float32:
                raise EmbeddingError("неверный dtype кеша")
            return validate_vectors(value[None, :], 1, self.config["dimension"], self.config["normalize_embeddings"])[0]
        except (OSError, ValueError, IndexError, TypeError, EOFError, EmbeddingError) as error:
            # Повреждённый элемент восстанавливается при следующем encode.
            from src.common.logging import get_logger
            get_logger("embeddings").debug("Повреждённый кеш: %s (%s)", path.name, type(error).__name__)
            self.corrupt += 1
            return None

    def put(self, text: str, vector: np.ndarray) -> None:
        write_array_atomic(self.root / f"{text_hash(text)}.npy", vector)
