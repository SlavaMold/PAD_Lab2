from pathlib import Path

import yaml

from src.common.paths import project_path
from . import fixed_size, overlap, paragraphs, sections

CHUNKING_VERSION = 1
STRATEGIES = {
    "fixed_size": ("Фиксированный размер", fixed_size.split),
    "overlap": ("Размер с overlap", overlap.split),
    "paragraphs": ("По абзацам", paragraphs.split),
    "sections": ("По заголовкам/секциям", sections.split),
}
METHOD_CHOICES = (*STRATEGIES, "all")


class ChunkingError(Exception):
    """Краткая причина ошибки, пригодная для консоли."""


def load_config(path: str | Path = "config/chunking.yaml") -> dict:
    with project_path(path).open(encoding="utf-8-sig") as stream:
        data = yaml.safe_load(stream) or {}
    if not isinstance(data, dict):
        raise ChunkingError("ожидается объект настроек")
    config = {
        "chunk_size": 800, "chunk_overlap": 150,
        "input_path": "data/processed/documents.jsonl", "output_dir": "data/chunked", **data,
    }
    for key in ("input_path", "output_dir"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ChunkingError(f"неверный параметр {key}")
    return config


def effective_parameters(method: str, config: dict) -> dict:
    if method not in STRATEGIES:
        raise ChunkingError("неизвестный способ разбиения")
    if method in {"paragraphs", "sections"}:
        return {}
    size = config["chunk_size"]
    if type(size) is not int or size < 1:
        raise ChunkingError("chunk_size должен быть положительным целым числом")
    parameters = {"chunk_size": size}
    if method == "overlap":
        overlap_size = config["chunk_overlap"]
        if type(overlap_size) is not int or not 0 <= overlap_size < size:
            raise ChunkingError("overlap должен быть от 0 до chunk_size - 1")
        parameters["chunk_overlap"] = overlap_size
    return parameters


def variant_name(parameters: dict) -> str:
    if not parameters:
        return "natural"
    name = f"chars_{parameters['chunk_size']}"
    if "chunk_overlap" in parameters:
        name += f"_overlap_{parameters['chunk_overlap']}"
    return name
