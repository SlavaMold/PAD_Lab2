"""Reset ONLY cooking-lab2 runtime; preserve input documents, secrets, source and models."""
import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.logging import get_logger, log_error

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "cooking-lab2"
logger = get_logger("purge")


def checked_path(path, root):
    """Compatibility contract for the Langfuse ledger; never follow external links."""
    path, root = Path(path).absolute(), Path(root).resolve()
    if path == root or not path.is_relative_to(root) or path.is_relative_to(root / "data/input_docs"):
        raise ValueError("Путь вне результатов lab2")
    for candidate in (path, *path.parents):
        if candidate == root:
            break
        if candidate.is_symlink() or getattr(candidate, "is_junction", lambda: False)():
            raise ValueError("Ссылки в пути очистки запрещены")
    if not path.resolve().is_relative_to(root):
        raise ValueError("Путь вне lab2")
    return path


@dataclass
class ResetStep:
    label: str
    reset: Callable[[], None]
    records: int = 0


def docker(*args):
    result = subprocess.run(["docker", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def prepare_compose(root):
    # Read-only inspection. Never remove resources belonging to lab1/another project.
    containers = docker("ps", "-aq", "--filter", f"label=com.docker.compose.project={PROJECT}").split()
    volumes = docker("volume", "ls", "-q", "--filter", f"label=com.docker.compose.project={PROJECT}").split()
    for identifier in containers:
        labels = json.loads(docker("inspect", identifier))[0]["Config"].get("Labels", {})
        if labels.get("com.docker.compose.project") != PROJECT:
            raise ValueError("Чужой Docker-проект")

    def reset():
        docker("compose", "-p", PROJECT, "-f", str(root / "compose.yaml"), "-f", str(root / "compose.rag.yaml"),
               "down", "--volumes", "--remove-orphans")

    return ResetStep("Контейнеры, БД, очереди и индекс lab2", reset, len(containers) + len(volumes))


def prepare_langfuse(root):
    ledger = root / "data/observability/traces.json"
    if not ledger.exists():
        return ResetStep("Langfuse", lambda: None)
    # Factory performs read-only validation; reset sends DELETE only for recorded IDs.
    from src.observability.cleanup import prepare_reset

    def step_type(label, records=0, reset=None):
        return ResetStep(label, reset or (lambda: None), records)
    return prepare_reset(root, step_type)


def prepare_data(root):
    base = root / "data"
    paths = []
    protected = base / "input_docs"

    def collect(folder):
        if folder.is_symlink() or getattr(folder, "is_junction", lambda: False)():
            raise ValueError("Ссылки в data запрещены")
        for path in folder.iterdir():
            if path == protected:
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(base.resolve()) or path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                raise ValueError("Путь очистки выходит за data")
            if path.is_dir():
                collect(path)
            paths.append(path)

    if base.exists():
        collect(base)

    def reset():
        for path in paths:
            if path.exists():
                if not path.resolve().is_relative_to(base.resolve()):
                    raise ValueError("Путь изменился после планирования")
                path.rmdir() if path.is_dir() else path.unlink()
    return ResetStep("Локальные результаты data (кроме input_docs)", reset, len(paths))


def prepare_kubernetes(root):
    """The lab3 factory only reads its isolated kubeconfig and owned namespace."""
    lab3 = root.parent / "lab3"
    if not (lab3 / ".local/kubeconfig").exists():
        return ResetStep("Kubernetes lab3", lambda: None)
    import importlib.util
    sys.path.insert(0, str(lab3))
    path = lab3 / "tools/reset_system.py"
    spec = importlib.util.spec_from_file_location("lab3_reset", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    steps = [factory() for factory in module.RESET_HANDLERS]

    def reset():
        for step in steps:
            step.reset()
    return ResetStep("Kubernetes lab3 и его результаты", reset, sum(s.records for s in steps))


RESET_HANDLERS = (prepare_langfuse, prepare_kubernetes, prepare_compose, prepare_data)


def run(dry_run=False, root=ROOT):
    root = Path(root).resolve()
    if root != ROOT:
        raise ValueError("Сброс разрешён только в корне lab2")
    steps = [factory(root) for factory in RESET_HANDLERS]
    for step in steps:
        logger.info("%s | объектов: %d%s", step.label, step.records, " | просмотр" if dry_run else "")
    if not dry_run:
        # No service may recreate a trace while remote/local traces are being cleared.
        docker("compose", "-p", PROJECT, "-f", str(root / "compose.yaml"), "-f", str(root / "compose.rag.yaml"), "stop")
        for step in steps:
            step.reset()
    logger.info("Готово | режим: %s | ошибок: 0", "просмотр" if dry_run else "сброс")
    return {"errors": 0, "steps": len(steps), "dry_run": dry_run}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сброс lab2; input_docs, модели и настройки сохраняются")
    parser.add_argument("--dry-run", action="store_true")
    try:
        raise SystemExit(int(run(**vars(parser.parse_args()))["errors"] > 0))
    except Exception as error:
        log_error(logger, "Сброс", error)
        raise SystemExit(1)
