import json
import time
import copy

import requests
from src.common.progress import stage

from .config import GenerationError


ANSWER_SCHEMA = {
    "type": "object", "properties": {
        "answer": {"type": "string"},
        "cited_sources": {"type": "array", "items": {"type": "integer"}},
        "insufficient_context": {"type": "boolean"},
    }, "required": ["answer", "cited_sources", "insufficient_context"], "additionalProperties": False,
}


class OllamaClient:
    def __init__(self, config):
        self.config = config
        self.session = requests.Session()
        self.session.trust_env = False  # Локальный запрос не должен уходить через системный proxy.

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.session.close()

    def request(self, method, route, body=None, *, stream=False):
        try:
            response = self.session.request(method, self.config["base_url"].rstrip("/") + route,
                                            json=body, stream=stream,
                                            timeout=(5, self.config["timeout_seconds"]))
            if not response.ok:
                try:
                    detail = response.text
                    status = response.status_code
                    response.close()
                    raise RuntimeError(f"Ollama HTTP {status}: {detail}")
                except RuntimeError as detail:
                    # Полный ответ остаётся только в цепочке DEBUG traceback.
                    raise GenerationError(f"Ollama | HTTP {status}; проверьте модель и память") from detail
            if stream:
                return response
            with response:
                data = response.json()
            if not isinstance(data, dict) or data.get("error"):
                raise ValueError(f"ошибка ответа Ollama: {data!r}")
            return data
        except requests.Timeout as error:
            raise GenerationError("Ollama не ответила вовремя") from error
        except requests.ConnectionError as error:
            raise GenerationError("Ollama недоступна; запустите контейнер ollama") from error
        except (ValueError, requests.RequestException) as error:
            raise GenerationError("повреждён ответ Ollama") from error

    def model_info(self):
        models = self.request("GET", "/api/tags").get("models")
        if not isinstance(models, list):
            raise GenerationError("неверный список моделей Ollama")
        row = next((m for m in models if isinstance(m, dict)
                    and self.config["model"] in (m.get("name"), m.get("model"))), None)
        if row is None:
            raise GenerationError("модель не скачана; выполните python -m src.generation.prepare_model")
        digest = row.get("digest")
        if not isinstance(digest, str) or not digest:
            raise GenerationError("Ollama не вернула digest модели")
        expected = self.config["expected_digest"]
        if expected is not None and digest.removeprefix("sha256:") != expected.removeprefix("sha256:"):
            raise GenerationError("digest модели изменился; проверьте версию весов")
        show = self.request("POST", "/api/show", {"model": self.config["model"]})
        if show.get("remote_model") or show.get("remote_host"):
            raise GenerationError("облачная модель не поддерживается этим этапом")
        details = show.get("details", row.get("details", {}))
        return {"name": self.config["model"], "digest": digest, "details": details,
                "ollama_version": self.request("GET", "/api/version").get("version")}

    def pull(self, progress=None):
        last_time = 0.0
        try:
            with self.request("POST", "/api/pull", {"model": self.config["model"], "stream": True}, stream=True) as response:
                last = None
                for line in response.iter_lines():
                    if not line:
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict) or row.get("error"):
                        raise ValueError(f"ошибка загрузки Ollama: {row!r}")
                    last = row.get("status")
                    if progress and time.monotonic() - last_time >= 30:
                        progress(row)
                        last_time = time.monotonic()
                if last != "success":
                    raise ValueError("поток загрузки оборван до success")
        except (ValueError, requests.RequestException) as error:
            raise GenerationError("не удалось скачать модель; повторите загрузку") from error

    def chat(self, messages, *, source_ids=None):
        schema = copy.deepcopy(ANSWER_SCHEMA)
        if source_ids is not None:
            schema["properties"]["cited_sources"]["items"]["enum"] = list(source_ids)
            schema["properties"]["cited_sources"]["maxItems"] = len(source_ids)
        with stage("generation", as_type="generation", model=self.config["model"], input=messages,
                   model_parameters={key: self.config[key] for key in ("temperature", "num_ctx", "num_predict", "think")}) as observation:
            response = self._chat(messages, schema, self.config["num_predict"])
            message = response.get("message")
            observation.update(output=message.get("content") if isinstance(message, dict) else None,
                               usage_details={"input": response.get("prompt_eval_count", 0), "output": response.get("eval_count", 0)})
            return response

    def verify(self, messages, *, source_ids=None):
        from .grounding import VERIFICATION_SCHEMA
        schema = copy.deepcopy(VERIFICATION_SCHEMA)
        if source_ids is not None:
            schema["properties"]["evidence"]["items"]["properties"]["source"]["enum"] = list(source_ids)
            schema["properties"]["evidence"]["maxItems"] = max(1, 4 * len(source_ids))
        with stage("verification_llm", as_type="generation", model=self.config["model"], input=messages) as observation:
            response = self._chat(messages, schema, self.config["verification_num_predict"])
            message = response.get("message")
            observation.update(output=message.get("content") if isinstance(message, dict) else None,
                               usage_details={"input": response.get("prompt_eval_count", 0), "output": response.get("eval_count", 0)})
            return response

    def _chat(self, messages, schema, num_predict):
        options = {key: self.config[key] for key in (
            "num_ctx", "num_predict", "num_thread", "temperature", "top_p", "top_k",
            "repeat_penalty", "presence_penalty", "seed")}
        options["num_predict"] = num_predict
        return self.request("POST", "/api/chat", {
            "model": self.config["model"], "messages": messages, "stream": False,
            "think": self.config["think"], "format": schema, "options": options,
            "keep_alive": self.config["keep_alive"], "truncate": False, "shift": False,
        })
