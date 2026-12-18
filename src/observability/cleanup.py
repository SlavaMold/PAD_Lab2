"""Сброс только трасс из локального реестра; без удаления чужих проектов."""
import json
import re

import requests

from src.common.storage import write_json_atomic
from .langfuse import ObservabilityError, project_key, settings


def prepare_reset(root, step_type):
    root = root.resolve()
    path = root / "data/observability/traces.json"
    if not path.exists():
        return step_type("Langfuse")
    # dry-run не импортирует SDK, не создаёт spans и не вызывает DELETE.
    from src.clear_my_system import checked_path
    checked_path(path, root)
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ObservabilityError("Langfuse: повреждён реестр трасс")
    if not rows:
        return step_type("Langfuse")
    config = settings(root, require_enabled=True)
    if not config["public_key"] or not config["secret_key"]:
        raise ObservabilityError("Langfuse: для сброса трасс нужны исходные ключи в .env")
    fingerprint = project_key(config)
    if any(not isinstance(row, dict) or row.get("project_key") != fingerprint
           or row.get("base_url") != config["base_url"]
           or not re.fullmatch(r"[a-f0-9]{32}", str(row.get("trace_id", ""))) for row in rows):
        raise ObservabilityError("Langfuse: реестр относится к другому проекту; восстановите исходные ключи")

    def reset():
        # План не должен устареть, например если UI продолжает принимать запросы.
        if json.loads(path.read_text(encoding="utf-8")) != rows:
            raise ObservabilityError("Langfuse: реестр изменился; остановите UI и повторите сброс")
        pending = list(rows)
        with requests.Session() as session:
            session.trust_env = False
            for row in rows:
                try:
                    with session.delete(config["base_url"] + "/api/public/traces/" + row["trace_id"],
                                        auth=(config["public_key"], config["secret_key"]), timeout=(5, 20)) as response:
                        if response.status_code not in {200, 202, 204, 404}:
                            raise ObservabilityError("Langfuse: удаление не подтверждено; локальный реестр сохранён")
                except requests.RequestException as error:
                    raise ObservabilityError("Langfuse недоступен; локальный реестр сохранён") from error
                pending.remove(row)
                write_json_atomic(path, pending)

    return step_type("Langfuse", records=len(rows), reset=reset)
