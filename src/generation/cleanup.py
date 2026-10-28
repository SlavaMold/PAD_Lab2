"""Остановка только Ollama этого compose-проекта перед очисткой models/ollama/."""
import json
import os
import subprocess
from pathlib import Path

from .config import GenerationError


def docker(*args):
    try:
        result = subprocess.run(["docker", *args], capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=45, check=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return result.stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise GenerationError("проверьте Docker перед сбросом кеша Ollama") from error


def container_ids(root):
    return docker("compose", "--project-directory", str(root), "--file", str(root / "compose.yaml"),
                  "--profile", "llm", "ps", "--all", "--quiet", "ollama").split()


def inspect_owned(container_id, root):
    rows = json.loads(docker("inspect", container_id))
    if not isinstance(rows, list) or len(rows) != 1:
        raise GenerationError("не удалось проверить контейнер Ollama")
    row = rows[0]
    labels = row.get("Config", {}).get("Labels", {})
    directory = labels.get("com.docker.compose.project.working_dir", "")
    if (labels.get("com.docker.compose.project") != "lab1"
            or labels.get("com.docker.compose.service") != "ollama" or not directory
            or os.path.normcase(str(Path(directory).resolve())) != os.path.normcase(str(root.resolve()))):
        raise GenerationError("контейнер Ollama не принадлежит этому проекту")
    return row


def prepare_reset(root, step_type):
    # Пользовательская Ollama вне compose и её глобальный кеш не затрагиваются.
    if not (root / "models/ollama").exists():
        return step_type("Ollama")
    if not (root / "compose.yaml").is_file():
        raise GenerationError("нет compose.yaml для проверки кеша Ollama")
    ids = container_ids(root)
    for container_id in ids:
        inspect_owned(container_id, root)

    def reset():
        if set(container_ids(root)) != set(ids):
            raise GenerationError("контейнер Ollama изменился; повторите сброс")
        for container_id in ids:
            if inspect_owned(container_id, root).get("State", {}).get("Running"):
                docker("stop", "--time", "20", container_id)

    return step_type("Ollama", reset=reset if ids else None)
