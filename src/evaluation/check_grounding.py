"""Проверка отказов RAG на размеченных вопросах; это не метрика фактической точности."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.documents import utc_now
from src.common.logging import get_logger, log_error
from src.common.paths import project_path
from src.common.storage import write_json_atomic, write_text_atomic
from src.evaluation.dataset import EvaluationError, load_questions, read_corpus
from src.generation.config import load_config as generation_config
from src.generation.prompt import PROMPT_VERSION, QwenTokenCounter
from src.generation.grounding import GUARD_VERSION
from src.generation.run_generation import run as generate
from src.retriever.session import RetrieverSession
from src.reranking.cross_encoder import CrossEncoderReranker, load_config as reranking_config

logger = get_logger("evaluation")
DEFAULT_IDS = ["q01", "q03", "q31", "q32", "q33", "q34", "q35"]


def summarize(rows):
    valid = [r for r in rows if not r["errors"]]
    positive = [r for r in valid if r["answerable"]]
    negative = [r for r in valid if not r["answerable"]]
    refused = lambda r: r["status"] == "insufficient_context"
    tp = sum(refused(r) for r in negative)
    fp = sum(refused(r) for r in positive)
    return {"questions": len(rows), "completed": len(valid), "errors": len(rows) - len(valid),
            "positive": len(positive), "negative": len(negative), "correct_refusals": tp,
            "unsafe_answers": len(negative) - tp, "false_refusals": fp,
            "refusal_recall": tp / len(negative) if negative else None,
            "false_refusal_rate": fp / len(positive) if positive else None,
            "answerability_accuracy": (tp + len(positive) - fp) / len(valid) if valid else None}


def run(*, ids=None, all_questions=False, questions_path="experiments/retrieval/questions.json",
        corpus_path="data/processed/documents.jsonl", config_path="config/generation.yaml", local_files_only=True,
        method=None, chunk_size=None, chunk_overlap=None):
    started = perf_counter()
    dataset = load_questions(questions_path, read_corpus(corpus_path))
    selected_ids = ids or DEFAULT_IDS
    known = {q["id"] for q in dataset["questions"]}
    if not all_questions and (len(set(selected_ids)) != len(selected_ids) or set(selected_ids) - known):
        raise EvaluationError("неизвестные или повторные ID вопросов")
    questions = [q for q in dataset["questions"] if all_questions or q["id"] in selected_ids]
    stamp = utc_now().replace(":", "").replace("-", "").replace("+0000", "Z")
    output = project_path("data/evaluation/grounding") / (stamp + "_" + uuid4().hex[:8])
    config = generation_config(config_path, local_files_only=local_files_only)
    counter = QwenTokenCounter(config)
    reranker = CrossEncoderReranker(reranking_config(local_files_only=local_files_only))
    rows = []
    logger.info("Проверка отказов | вопросов: %d | защита: %s", len(questions), config["verify_grounding"])
    with RetrieverSession(local_files_only=local_files_only) as session:
        for question in questions:
            row = {"question_id": question["id"], "query": question["query"], "split": question["split"],
                   "answerable": question["answerable"], "expected_answer": question.get("expected_answer"), "errors": 0}
            try:
                result = generate(question["query"], config_path, local_files_only=local_files_only,
                                  method=method, chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                                  token_counter=counter, retrieval_options={"session": session, "reranker": reranker})
                row.update(status=result["status"], answer=result["answer"], cited_sources=result["cited_sources"],
                           report_path=str(Path(result["output_path"]) / "report.json"),
                           refusal_reason=result.get("refusal_reason"), seconds=result["stats"]["total_seconds"],
                           model=result["model"], retrieval_count=result["retrieval"]["stats"]["selected"])
                row["correct_decision"] = (result["status"] == "answered") == question["answerable"]
                logger.info("%s | %s | ожидается: %s", question["id"], result["status"],
                            "ответ" if question["answerable"] else "недостаточно данных")
            except Exception as error:
                row.update(status="error", errors=1, error_type=type(error).__name__)
                log_error(logger, question["id"], error)
            rows.append(row)
            write_text_atomic(output / "per_query.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    summary = summarize(rows)
    report = {"schema_version": 1, "generated_at": utc_now(), "dataset_sha256": dataset["source_sha256"],
              "implementation": {"prompt_version": PROMPT_VERSION, "guard_version": GUARD_VERSION},
              "settings": config, "summary": summary, "seconds": perf_counter() - started,
              "scope": "Проверка отказов на выбранных вопросах. Не оценка Faithfulness или истинности всех ответов.",
              "complete": len(rows) == len(questions) and summary["errors"] == 0}
    report["checks_passed"] = report["complete"] and not summary["false_refusals"] and not summary["unsafe_answers"]
    write_json_atomic(output / "report.json", report)
    write_text_atomic(output / "report.md", "# Проверка недостаточных данных\n\n"
                      + report["scope"] + "\n\n"
                      + "\n".join(f"- {k}: {v}" for k, v in summary.items()) + "\n\n"
                      + "answerability_accuracy проверяет только ответ/отказ, не правильность содержания.\n"
                      + "Положительные ответы следует отдельно оценить по expected_answer и цитатам.\n"
                      + "Выборка для разработки защиты; после настройки нужен независимый test-набор.\n")
    write_json_atomic(output.parent / "latest.json", {"path": str(output), "errors": summary["errors"], "generated_at": utc_now()})
    logger.info("Готово | верных отказов: %d | ложных: %d | без основания: %d | ошибок: %d",
                summary["correct_refusals"], summary["false_refusals"], summary["unsafe_answers"], summary["errors"])
    return {"path": str(output), **report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ids", nargs="+")
    group.add_argument("--all", dest="all_questions", action="store_true")
    parser.add_argument("--questions", dest="questions_path", default="experiments/retrieval/questions.json")
    parser.add_argument("--corpus", dest="corpus_path", default="data/processed/documents.jsonl")
    parser.add_argument("--config", dest="config_path", default="config/generation.yaml")
    parser.add_argument("--method", choices=("fixed_size", "overlap", "paragraphs", "sections"))
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    try:
        return int(not run(**vars(parser.parse_args()))["checks_passed"])
    except KeyboardInterrupt:
        logger.info("Проверка отменена")
        return 130
    except Exception as error:
        log_error(logger, "Проверка отказов | ошибок: 1", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
