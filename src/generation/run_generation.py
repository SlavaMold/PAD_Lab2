import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.documents import utc_now
from src.common.logging import brief_error, get_logger, log_error, source_label
from src.common.paths import project_path
from src.common.progress import stage
from src.common.storage import write_json_atomic, write_text_atomic
from src.generation.client import OllamaClient
from src.generation.config import GenerationError, load_config
from src.generation.grounding import check_grounding
from src.generation.prompt import (
    PROMPT_VERSION, REFUSAL, QwenTokenCounter, build_prompt, validate_answer, validate_retrieval,
)

logger = get_logger("generation")


def answer_markdown(report):
    lines = ["# Ответ", "", report["answer"], ""]
    used = [s for s in report["sources"] if s["number"] in report["cited_sources"]]
    if used:
        lines += ["## Источники", ""]
        for s in used:
            lines.append(f"[{s['number']}] {s['title']} — {s['source']} (chunk_id: {s['chunk_id']})")
            lines.append("")
    return "\n".join(lines)


def save_report(output, report):
    write_json_atomic(output / "report.json", report)
    if report["status"] != "error":
        write_text_atomic(output / "answer.md", answer_markdown(report))
    else:
        # Если публикация latest.json оборвалась после записи ответа, не оставляем
        # answer.md в каталоге запуска, который теперь отмечен как ошибочный.
        (output / "answer.md").unlink(missing_ok=True)
    write_json_atomic(output.parent / "latest.json", {
        "run_id": report["run_id"], "path": str(output), "status": report["status"],
        "errors": report["errors"], "generated_at": report["generated_at"],
    })


def run(query=None, config_path="config/generation.yaml", *, retrieval_result=None, input_path=None,
        retrieval_config="config/retrieval.yaml", vectorstore_config="config/qdrant.yaml",
        embeddings_config="config/embeddings.yaml", reranking_config="config/reranking.yaml",
        method=None, chunk_size=None, chunk_overlap=None, candidate_k=None, context_k=None,
        no_rerank=False, local=None, local_files_only=None, client=None, token_counter=None,
        retrieval_options=None, persist_result=True):
    started = perf_counter()
    config = load_config(config_path, local_files_only=local_files_only)
    run_id = utc_now().replace(":", "").replace("-", "").replace("+0000", "Z") + "_" + uuid4().hex[:8]
    output = project_path(config["output_dir"]) / run_id
    report = {"schema_version": 1, "run_id": run_id, "generated_at": utc_now(),
              "status": "error", "errors": 1, "query": query, "settings": config,
              "prompt_version": PROMPT_VERSION, "model": None, "llm_called": False,
              "sources": [], "cited_sources": [], "answer": None, "stats": {}}
    logger.info("Старт | %s | thinking: %s | контекст: %d токенов",
                config["model"], "да" if config["think"] else "нет", config["num_ctx"])
    try:
        if retrieval_result is not None and input_path is not None:
            raise GenerationError("выберите один источник контекста")
        if input_path is not None:
            path = project_path(input_path)
            raw = path.read_bytes()
            retrieval_result = json.loads(raw.decode("utf-8-sig"))
            report["retrieval_input"] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
        elif retrieval_result is None:
            if not isinstance(query, str) or not query.strip():
                raise GenerationError("укажите непустой вопрос через --query")
            from src.retriever.run_retrieval import run as retrieve
            options = dict(retrieval_options or {})
            options.update({"vectorstore_config": vectorstore_config, "embeddings_config": embeddings_config,
                            "reranking_config": reranking_config, "method": method, "chunk_size": chunk_size,
                            "chunk_overlap": chunk_overlap, "candidate_k": candidate_k, "context_k": context_k,
                            "no_rerank": no_rerank, "local": local, "local_files_only": local_files_only})
            if not persist_result:
                options["persist_result"] = False
            retrieval_result = retrieve(query, retrieval_config, **options)
        validate_retrieval(retrieval_result, query)
        report["retrieval"] = copy.deepcopy(retrieval_result)
        report["query"] = retrieval_result["query"].strip()
        if not retrieval_result["hits"]:
            # Отрицательный результат поиска не требует ни токенизатора, ни сервера LLM.
            report.update(status="insufficient_context", errors=0, answer=REFUSAL,
                          refusal_reason="empty_retrieval", insufficient_context=True)
        else:
            if client is None:
                with OllamaClient(config) as active:
                    generate(report, retrieval_result, config, active, token_counter)
            else:
                generate(report, retrieval_result, config, client, token_counter)
        report["stats"]["total_seconds"] = perf_counter() - started
        report["output_path"] = str(output)
        if persist_result:
            save_report(output, report)
        else:
            report.pop("output_path", None)
        logger.info("Готово | %s | источников: %d | %.1f с | ошибок: 0",
                    report["status"], len(report["cited_sources"]), report["stats"]["total_seconds"])
        return report
    except Exception as error:
        report.update(status="error", errors=1, answer=None, error=brief_error(error))
        report["stats"]["total_seconds"] = perf_counter() - started
        if persist_result:
            save_report(output, report)
        raise


def generate(report, retrieval, config, client, counter):
    # Проверяем сервер до скачивания токенизатора: нет скрытой загрузки весов по запросу.
    report["model"] = client.model_info()
    counter = counter if counter is not None else QwenTokenCounter(config)
    with stage("prompt") as observation:
        prompt = build_prompt(retrieval, config, counter)
        observation.update(metadata={"sources": len(prompt["sources"]), "tokens": prompt["prompt_tokens_estimate"],
                                     "cleaned_sections": len(prompt["nutrition_filtered_chunk_ids"])})
    report["prompt"] = prompt
    report["sources"] = prompt["sources"]
    logger.info("Контекст | фрагментов: %d | не вошло: %d | очищено разделов: %d | токенов HF: %d | бюджет: %d",
                len(prompt["sources"]), len(prompt["dropped_chunk_ids"]),
                len(prompt["nutrition_filtered_chunk_ids"]),
                prompt["prompt_tokens_estimate"], prompt["prompt_budget"])
    if not prompt["sources"]:
        report.update(status="insufficient_context", errors=0, answer=REFUSAL,
                      refusal_reason="ambiguous_source_data" if len(prompt["excluded_chunk_ids"]) == len(retrieval["hits"])
                      else "context_budget", insufficient_context=True)
        return
    report["llm_called"] = True
    started = perf_counter()
    response = client.chat(prompt["messages"], source_ids=[s["number"] for s in prompt["sources"]])
    generation_seconds = perf_counter() - started
    report["response"] = response
    data = validate_answer(response, len(prompt["sources"]), allow_unverified_citations=config["verify_grounding"])
    for key in ("prompt_eval_count", "eval_count", "total_duration", "load_duration",
                "prompt_eval_duration", "eval_duration"):
        value = response.get(key)
        if value is not None and (type(value) is not int or value < 0):
            raise GenerationError("Ollama вернула неверные счётчики токенов или времени")
    prompt_tokens = response.get("prompt_eval_count")
    if prompt_tokens is not None and prompt_tokens + config["num_predict"] > config["num_ctx"]:
        raise GenerationError("фактический prompt не оставляет бюджета для ответа")
    logger.info("Qwen | вход: %s | выход: %s токенов | %.1f с",
                response.get("prompt_eval_count", "—"), response.get("eval_count", "—"), generation_seconds)
    report["grounding"] = {}
    with stage("grounding", as_type="guardrail") as observation:
        data, grounding = check_grounding(report["query"], data, prompt["sources"], config, client, counter,
                                         audit=report["grounding"])
        observation.update(metadata={"status": grounding["status"], "reason": grounding["reason"],
                                     "evidence_count": len(grounding.get("evidence", []))})
    report["grounding"] = grounding
    if data["insufficient_context"]:
        report["refusal_reason"] = grounding["reason"]
    check_label = {"passed": "подтверждено", "refused": "недостаточно подтверждений",
                   "not_needed": "отказ модели", "disabled": "отключена"}.get(grounding["status"], grounding["status"])
    logger.info("Проверка контекста | %s | %.1f с", check_label, grounding["seconds"])
    report.update(data)
    report.update(status="insufficient_context" if data["insufficient_context"] else "answered", errors=0)
    report["stats"].update({"generation_seconds": generation_seconds,
                           "verification_seconds": grounding["seconds"],
                           **{key: response[key] for key in (
                               "prompt_eval_count", "eval_count", "total_duration", "load_duration",
                               "prompt_eval_duration", "eval_duration") if key in response}})
    duration = response.get("eval_duration", 0)
    report["stats"]["tokens_per_second"] = (response.get("eval_count", 0) * 1e9 / duration) if duration else None


def display_answer(report):
    print("\n" + report["answer"])
    used = [s for s in report["sources"] if s["number"] in report["cited_sources"]]
    if used:
        print("\nИсточники:")
        for s in used:
            # Полный URL и оригинальный текст остаются в файлах результата.
            title = " ".join(s["title"].split())[:70]
            print(f"[{s['number']}] {title} | {source_label(s['source'])}")
    print("\nСохранено: " + str(Path(report["output_path"]) / "answer.md"))


def main():
    parser = argparse.ArgumentParser(description="Вопрос → retrieval → Qwen3.5 → ответ с источниками")
    parser.add_argument("--query")
    parser.add_argument("--config", dest="config_path", default="config/generation.yaml")
    parser.add_argument("--retrieval-input", dest="input_path", help="Готовый retrieval_result.json без повторного поиска")
    parser.add_argument("--retrieval-config", default="config/retrieval.yaml")
    parser.add_argument("--vectorstore-config", default="config/qdrant.yaml")
    parser.add_argument("--embeddings-config", default="config/embeddings.yaml")
    parser.add_argument("--reranking-config", default="config/reranking.yaml")
    parser.add_argument("--method", choices=("fixed_size", "overlap", "paragraphs", "sections"))
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--candidate-k", type=int)
    parser.add_argument("--context-k", type=int)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--local", action="store_true", default=None)
    parser.add_argument("--local-files-only", action="store_true", default=None)
    args = parser.parse_args()
    if not args.input_path and not args.query:
        parser.error("укажите --query или --retrieval-input")
    try:
        report = run(**vars(args))
        display_answer(report)
        return int(report["errors"] > 0)
    except KeyboardInterrupt:
        logger.info("Генерация отменена")
        return 130
    except Exception as error:
        log_error(logger, "Генерация | ошибок: 1", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
