import argparse
import csv
import io
import json
import math
import platform
import random
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.chinking.config import effective_parameters
from src.common.documents import utc_now, text_hash
from src.common.logging import get_logger, log_error
from src.common.paths import project_path
from src.common.storage import write_json_atomic, write_text_atomic
from src.evaluation.dataset import EvaluationError, read_corpus, load_questions, validate_chunks, relevant_ids
from src.evaluation.metrics import metrics
from src.retriever.config import load_config as retrieval_config
from src.retriever.filters import filter_candidates, select_context
from src.retriever.session import RetrieverSession
from src.reranking.cross_encoder import CrossEncoderReranker, load_config as reranker_config

logger = get_logger("evaluation")


def load_config(path="config/evaluation.yaml", *, methods=None, repeats=None, no_rerank=False):
    with project_path(path).open(encoding="utf-8-sig") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise EvaluationError("ожидается объект настроек эксперимента")
    for key in ("questions_path", "corpus_path", "output_dir"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise EvaluationError(f"неверный {key}")
    profiles = config.get("profiles")
    if not isinstance(profiles, list) or not profiles:
        raise EvaluationError("не заданы стратегии эксперимента")
    seen = set()
    for profile in profiles:
        try:
            if effective_parameters(profile["method"], profile["parameters"]) != profile["parameters"]:
                raise ValueError()
        except Exception as error:
            raise EvaluationError("неверные параметры стратегии") from error
        key = json.dumps(profile, sort_keys=True)
        if key in seen:
            raise EvaluationError("повторная стратегия эксперимента")
        seen.add(key)
    if methods:
        if set(methods) - {p["method"] for p in profiles}:
            raise EvaluationError("запрошена стратегия вне конфигурации")
        config["profiles"] = [p for p in profiles if p["method"] in methods]
    if repeats is not None:
        config["repeats"] = repeats
    if no_rerank:
        config["with_reranker"] = False
    for key in ("ks", "thresholds"):
        if not isinstance(config.get(key), list) or not config[key] or len(set(config[key])) != len(config[key]):
            raise EvaluationError(f"неверный {key}")
    if any(type(k) is not int or not 1 <= k <= 100 for k in config["ks"]):
        raise EvaluationError("K должен быть целым от 1 до 100")
    if any(type(t) not in (int, float) or not math.isfinite(t) or not -1 <= t <= 1 for t in config["thresholds"]):
        raise EvaluationError("порог Cosine должен быть от -1 до 1")
    for key in ("repeats", "filter_context_k"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise EvaluationError(f"неверный {key}")
    if config["filter_context_k"] > max(config["ks"]):
        raise EvaluationError("filter_context_k больше максимального K")
    if type(config.get("warmups")) is not int or config["warmups"] < 0 or type(config.get("seed")) is not int:
        raise EvaluationError("неверные warmups или seed")
    if any(type(config.get(key)) is not bool for key in ("exact_search", "with_reranker")):
        raise EvaluationError("неверные exact_search или with_reranker")
    return config


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        for split in ("all", row["split"]):
            grouped[(row["method"], row["variant"], split, row["mode"], row["k"], row["threshold"])].append(row)
    result = []
    for (method, variant, split, mode, k, threshold), items in grouped.items():
        record = {"method": method, "variant": variant, "split": split, "mode": mode, "k": k,
                  "threshold": threshold, "questions": len(items), "positive": sum(r["answerable"] for r in items)}
        for metric in ("precision", "recall", "hit_rate", "mrr", "ndcg", "evidence_coverage", "all_evidence", "empty_rate"):
            values = [r["metrics"][metric] for r in items if r["metrics"][metric] is not None]
            record[metric] = mean(values) if values else None
        record["context_chars"] = mean(r["context_chars"] for r in items)
        record["returned"] = mean(r["returned"] for r in items)
        times = [t for r in items for t in r["search_samples"]]
        record["search_median_ms"] = float(np.median(times)) * 1000 if times else None
        record["search_p95_ms"] = float(np.percentile(times, 95)) * 1000 if times else None
        record["rerank_mean_seconds"] = mean(r["rerank_seconds"] for r in items)
        result.append(record)
    return result


def write_report(folder, settings, rows, errors, snapshots, dataset_hash, elapsed):
    summary = summarize(rows)
    report = {"schema_version": 1, "generated_at": utc_now(), "settings": settings,
              "dataset_sha256": dataset_hash, "collections": snapshots, "errors": errors,
              "seconds": elapsed, "summary": summary, "evaluated_rows": len(rows)}
    write_json_atomic(folder / "report.json", report)
    write_text_atomic(folder / "per_query.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    buffer = io.StringIO(newline="")
    if summary:
        writer = csv.DictWriter(buffer, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    write_text_atomic(folder / "summary.csv", buffer.getvalue())
    lines = ["# Эксперимент retrieval до генерации ответа", "", f"Ошибок: {len(errors)}. Строк оценки: {len(rows)}.", "",
             "Положительные вопросы: macro-усреднение Precision@K, Recall@K, HitRate, MRR@K, nDCG@K. "
             "Релевантность определяется пересечением чанка с явно отмеченной цитатой. Evidence coverage — доля "
             "цитат, полностью покрытых объединением найденных интервалов; all evidence требует покрытия всех цитат.", "",
             "Для отрицательных вопросов positive-метрики исключены; empty rate — доля пустых выдач, "
             "а не гарантия корректного отказа LLM. Фильтрация не распознаёт отсутствие конкретного факта в похожем рецепте.", "",
             "Dense и rerank используют один Top-max(K). У rerank кандидатов всегда max(K); K ограничивает выдачу "
             "после сортировки. Это сравнение reranker при одинаковом числе кандидатов. Precision делится на K, "
             "в том числе при неполной выдаче после фильтров. Невозвращённые позиции дают нулевую точность.", "",
             "Тайминги поиска измерены отдельными запросами с каждым K, одним клиентом, повторениями в "
             "перемешанном порядке и уже вычисленным вектором. Модель загружается один раз; её загрузка исключена "
             "из задержки reranker. Для filters время поиска относится к исходному Top-max(K), не к context K.", "",
             "Dev и test разделены в таблице. Пороги/конфигурации выбираются по dev; test служит контрольной оценкой. "
             "Разметка небольшая и ограничена конкретными цитатами; не все возможные ответы перечислены. "
             "При сравнении chunking ориентируйтесь также на evidence coverage: chunk Recall зависит от стратегии.", "",
             "| Стратегия | Split | Режим | K | Порог | Recall | Precision | HitRate | MRR | Полное покрытие | Пусто (negative) | мс median |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return "—" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)
    for r in summary:
        if r["split"] == "all":
            continue
        lines.append("| " + " | ".join(fmt(r[key]) for key in ("method", "split", "mode", "k", "threshold", "recall", "precision",
                                                                   "hit_rate", "mrr", "all_evidence", "empty_rate", "search_median_ms")) + " |")
    lines.extend(["", "## Наблюдения", "", "Эти числа описывают данный прогон; настройки не выбираются автоматически по test.", ""])
    cutoff = min(settings["ks"], key=lambda k: abs(k - 5))
    for profile in settings["profiles"]:
        from src.chinking.config import variant_name
        method, variant = profile["method"], variant_name(profile["parameters"])
        for split in ("dev", "test"):
            selected = [r for r in summary if r["method"] == method and r["variant"] == variant
                        and r["split"] == split and r["k"] == cutoff]
            dense = next((r for r in selected if r["mode"] == "dense"), None)
            rerank = next((r for r in selected if r["mode"] == "rerank"), None)
            if dense and rerank and dense["recall"] is not None and rerank["recall"] is not None:
                lines.append(f"- {method}/{variant}, {split}, K={cutoff}: Recall "
                             f"{dense['recall']:.3f} → {rerank['recall']:.3f}; полное покрытие цитат "
                             f"{dense['all_evidence']:.3f} → {rerank['all_evidence']:.3f} при добавлении reranker.")
    lines.extend(["", "Увеличение K расширяет контекст; выбор K и порога требует компромисса между полнотой, "
                  "шумом и объёмом. Высокий порог может удалить полезные факты. Пустая выдача по отрицательному "
                  "вопросу ещё не доказывает, что система умеет распознавать отсутствие факта внутри близкого рецепта."])
    if errors:
        lines.extend(["", "Не все конфигурации завершились; сводка неполная. Подробности — report.json и logs/pipeline.log."])
    write_text_atomic(folder / "report.md", "\n".join(lines) + "\n")
    return report


def run(config_path="config/evaluation.yaml", *, vectorstore_config="config/qdrant.yaml",
        embeddings_config="config/embeddings.yaml", reranking_config="config/reranking.yaml",
        retrieval_config_path="config/retrieval.yaml", methods=None, repeats=None, no_rerank=False,
        local=None, local_files_only=None, session=None, reranker=None):
    started = perf_counter()
    settings = load_config(config_path, methods=methods, repeats=repeats, no_rerank=no_rerank)
    docs = read_corpus(settings["corpus_path"])
    dataset = load_questions(settings["questions_path"], docs)
    questions = dataset["questions"]
    folder = project_path(settings["output_dir"]) / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    rows, errors, snapshots = [], [], []
    max_k = max(settings["ks"])
    filtering = retrieval_config(retrieval_config_path)
    if settings["with_reranker"]:
        reranker = reranker if reranker is not None else CrossEncoderReranker(
            reranker_config(reranking_config, local_files_only=local_files_only))
    else:
        reranker = None
    settings["retrieval_filters"] = filtering
    settings["reranker_spec"] = reranker.spec() if reranker is not None else None
    settings["reranker_runtime"] = getattr(reranker, "config", None)
    settings["runtime"] = {"python": platform.python_version(), "platform": platform.platform()}
    logger.info("Старт | вопросов: %d | стратегий: %d | K: %s", len(questions), len(settings["profiles"]), ",".join(map(str, settings["ks"])))

    def evaluate(active):
        from src.chinking.config import variant_name
        # Все источники и qrels проверяются до запуска моделей.
        prepared = []
        for profile in settings["profiles"]:
            chunks = active.chunks(profile["method"], profile["parameters"])
            validate_chunks(chunks, docs)
            qrels = {q["id"]: relevant_ids(q, chunks) for q in questions}
            if any(q["answerable"] and not qrels[q["id"]] for q in questions):
                raise EvaluationError("в коллекции отсутствуют эталонные фрагменты")
            snapshot = active.profile(profile["method"], profile["parameters"])
            snapshots.append({"profile": profile, **snapshot, "mode": getattr(active, "config", {}).get("mode", "test")})
            prepared.append((profile, qrels))
        write_json_atomic(folder / "qrels.json", [{"profile": p, "questions": {key: sorted(ids) for key, ids in qr.items()}}
                                                   for p, qr in prepared])
        vectors = {q["id"]: active.encode_query(q["query"]) for q in questions}
        if reranker is not None:
            # Загрузка и первый inference не входят в оценку задержки reranker.
            first = prepared[0][0]
            sample = active.search(questions[0]["query"], **first, top_k=1, vector=vectors[questions[0]["id"]])
            reranker.rerank(questions[0]["query"], sample["hits"], log=False)
        for profile_index, (profile, qrels) in enumerate(prepared):
            label = f"{profile['method']}/{variant_name(profile['parameters'])}"
            before = len(rows)
            try:
                rng = random.Random(settings["seed"] + profile_index)
                for _ in range(settings["warmups"]):
                    active.search(questions[0]["query"], **profile, top_k=max_k, vector=vectors[questions[0]["id"]], exact=settings["exact_search"])
                for index, question in enumerate(questions):
                    vector = vectors[question["id"]]
                    found = active.search(question["query"], **profile, top_k=max_k, vector=vector, exact=settings["exact_search"])
                    timings = {k: [] for k in settings["ks"]}
                    order = settings["ks"] * settings["repeats"]
                    rng.shuffle(order)
                    for k in order:
                        measured = active.search(question["query"], **profile, top_k=k, vector=vector, exact=settings["exact_search"])
                        timings[k].append(measured["search_seconds"])
                    raw = found["hits"]
                    ranked, rerank_stats = reranker.rerank(question["query"], raw, log=False) if reranker is not None else (raw, {"seconds": 0.0})

                    def add(mode, k, hits, threshold=None, context=None):
                        rows.append({"question_id": question["id"], "split": question["split"], "answerable": question["answerable"],
                                     "method": profile["method"], "variant": variant_name(profile["parameters"]),
                                     "mode": mode, "k": k, "threshold": threshold, "returned": len(hits),
                                     "context_chars": len(context) if context is not None else sum(len(h["payload"]["content"]) for h in hits),
                                     "metrics": metrics(question, hits, qrels[question["id"]], k),
                                     "search_samples": timings[max_k if mode == "filters" else k],
                                     "rerank_seconds": rerank_stats["seconds"] if mode != "dense" else 0.0,
                                     "hits": [{"chunk_id": h["payload"]["chunk_id"], "document_id": h["payload"]["document_id"],
                                               "score": h["score"], "rerank_score": h.get("rerank_score")} for h in hits]})
                    for k in settings["ks"]:
                        add("dense", k, raw[:k])
                        if reranker is not None:
                            add("rerank", k, ranked[:k])
                    for threshold in settings["thresholds"]:
                        config = {**filtering, "rerank": reranker is not None, "similarity_threshold": threshold,
                                  "context_k": settings["filter_context_k"], "candidate_k": max_k}
                        retained, _ = filter_candidates(raw, config)
                        allowed = {h["id"] for h in retained}
                        order_hits = [h for h in ranked if h["id"] in allowed] if reranker is not None else retained
                        selected, context, _ = select_context(order_hits, config)
                        add("filters", settings["filter_context_k"], selected, threshold, context)
                    if (index + 1) % 5 == 0 or index + 1 == len(questions):
                        logger.info("%s | вопросов: %d/%d", label, index + 1, len(questions))
                logger.info("%s | завершено | строк: %d", label, len(rows) - before)
                write_text_atomic(folder / "per_query.partial.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
            except Exception as error:
                errors.append({"profile": profile, "completed_rows": len(rows) - before, "error_type": type(error).__name__})
                log_error(logger, label, error)

    try:
        if session is not None:
            evaluate(session)
        else:
            with RetrieverSession(vectorstore_config, embeddings_config, local=local, local_files_only=local_files_only) as active:
                evaluate(active)
    except Exception as error:
        errors.append({"stage": "preparation", "error_type": type(error).__name__})
        log_error(logger, "Подготовка эксперимента", error)
    digest = dataset["source_sha256"]
    report = write_report(folder, settings, rows, errors, snapshots, digest, perf_counter() - started)
    write_json_atomic(project_path(settings["output_dir"]) / "latest.json", {"path": folder.as_posix(), "errors": len(errors), "generated_at": utc_now()})
    logger.info("Готово | строк: %d | ошибок: %d | %.1f с", len(rows), len(errors), report["seconds"])
    logger.info("Результаты | %s", folder.name)
    return {"errors": len(errors), "path": folder.as_posix(), "rows": len(rows), "summary": report["summary"]}


def main():
    parser = argparse.ArgumentParser(description="Сравнение Top-K, chunking, reranker и фильтров")
    parser.add_argument("--config", dest="config_path", default="config/evaluation.yaml")
    parser.add_argument("--vectorstore-config", default="config/qdrant.yaml")
    parser.add_argument("--embeddings-config", default="config/embeddings.yaml")
    parser.add_argument("--reranking-config", default="config/reranking.yaml")
    parser.add_argument("--retrieval-config", dest="retrieval_config_path", default="config/retrieval.yaml")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--local", action="store_true", default=None)
    parser.add_argument("--local-files-only", action="store_true", default=None)
    args = parser.parse_args()
    try:
        return int(run(**vars(args))["errors"] > 0)
    except KeyboardInterrupt:
        logger.info("Эксперимент отменён")
        return 130
    except Exception as error:
        log_error(logger, "Эксперимент", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
