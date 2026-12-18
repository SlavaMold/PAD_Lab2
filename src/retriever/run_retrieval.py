import argparse
import sys
from pathlib import Path
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.chinking.config import STRATEGIES, effective_parameters
from src.common.documents import utc_now
from src.common.logging import get_logger, log_error, source_label
from src.common.paths import project_path
from src.common.progress import stage
from src.common.storage import write_json_atomic, write_text_atomic
from src.retriever.config import load_config, validate_config
from src.retriever.filters import filter_candidates, select_context
from src.retriever.session import RetrieverSession
from src.reranking.cross_encoder import CrossEncoderReranker, load_config as reranker_config

logger = get_logger("retriever")


def run(query, config_path="config/retrieval.yaml", *, vectorstore_config="config/qdrant.yaml",
        embeddings_config="config/embeddings.yaml", reranking_config="config/reranking.yaml",
        method=None, parameters=None, chunk_size=None, chunk_overlap=None, candidate_k=None, context_k=None,
        no_rerank=False, similarity_threshold=None, source_types=None, document_ids=None,
        local=None, local_files_only=None, session=None, reranker=None, persist_result=True) -> dict:
    started = perf_counter()
    config = load_config(config_path, candidate_k=candidate_k, context_k=context_k,
                         similarity_threshold=similarity_threshold, source_types=source_types, document_ids=document_ids)
    if parameters is not None:
        config["parameters"] = parameters
    if method is not None or chunk_size is not None or chunk_overlap is not None:
        config["method"] = method or config["method"]
        options = {"chunk_size": 800, "chunk_overlap": 150, **config["parameters"]}
        if chunk_size is not None:
            options["chunk_size"] = chunk_size
        if chunk_overlap is not None:
            options["chunk_overlap"] = chunk_overlap
        config["parameters"] = effective_parameters(config["method"], options)
    if no_rerank:
        config["rerank"] = False
    validate_config(config)
    logger.info("Старт | %s | кандидатов: %d | контекст: %d | reranker: %s",
                config["method"], config["candidate_k"], config["context_k"], "да" if config["rerank"] else "нет")

    def retrieve(active):
        return active.search(query, method=config["method"], parameters=config["parameters"],
                             top_k=config["candidate_k"], exact=config["exact_search"],
                             source_types=config["source_types"], document_ids=config["document_ids"])

    if session is None:
        with RetrieverSession(vectorstore_config, embeddings_config, local=local, local_files_only=local_files_only) as active:
            found = retrieve(active)
    else:
        found = retrieve(session)
    logger.info("Qdrant | найдено: %d | %.3f с", len(found["hits"]), found["search_seconds"])
    with stage("prefilter") as observation:
        filtered, pre_stats = filter_candidates(found["hits"], config)
        observation.update(metadata={"before": len(found["hits"]), "after": len(filtered)})
    reranking_stats, spec = {"seconds": 0.0, "windows": 0, "candidates": 0}, None
    if config["rerank"] and filtered:
        reranker = reranker if reranker is not None else CrossEncoderReranker(
            reranker_config(reranking_config, local_files_only=local_files_only))
        with stage("reranking", input=query) as observation:
            ranked, reranking_stats = reranker.rerank(query, filtered)
            observation.update(metadata=reranking_stats)
        spec = reranker.spec()
    else:
        ranked = filtered
    with stage("context_filter") as observation:
        selected, context, post_stats = select_context(ranked, config)
        observation.update(metadata={"selected": len(selected), "context_chars": len(context)})
    report = {
        "schema_version": 1, "generated_at": utc_now(), "query": query.strip(), "settings": config,
        "alias": found["alias"], "collection": found["collection"], "model_fingerprint": found["model_fingerprint"],
        "reranker": spec, "candidates": found["hits"], "ranked": ranked, "hits": selected, "context": context,
        "status": "context_ready" if selected else "empty_context", "errors": 0,
        "stats": {"retrieved": len(found["hits"]), "after_prefilter": len(filtered), "selected": len(selected),
                  "context_chars": len(context), "search_seconds": found["search_seconds"],
                  "reranking": reranking_stats, "prefilter": pre_stats, "selection": post_stats,
                  "total_seconds": perf_counter() - started},
    }
    if persist_result:
        output = project_path(config["output_dir"])
        write_text_atomic(output / "context.txt", context)
        write_json_atomic(output / "retrieval_result.json", report)
    logger.info("Фильтры | до reranker: %d | выбрано: %d | символов: %d", len(filtered), len(selected), len(context))
    for index, hit in enumerate(selected[:3], 1):
        p = hit["payload"]
        logger.info("%d. %s | %s", index, str(p.get("title", "Без названия"))[:65],
                    source_label(str(p.get("source") or p.get("raw_path") or "источник не указан")))
    logger.info("Готово | %s | %.1f с | ошибок: 0", report["status"], report["stats"]["total_seconds"])
    return report


def main():
    parser = argparse.ArgumentParser(description="Retriever → reranker → фильтры → контекст")
    parser.add_argument("--query", default="Как приготовить курицу с овощами?")
    parser.add_argument("--config", dest="config_path", default="config/retrieval.yaml")
    parser.add_argument("--vectorstore-config", default="config/qdrant.yaml")
    parser.add_argument("--embeddings-config", default="config/embeddings.yaml")
    parser.add_argument("--reranking-config", default="config/reranking.yaml")
    parser.add_argument("--method", choices=STRATEGIES)
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--candidate-k", type=int)
    parser.add_argument("--context-k", type=int)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--similarity-threshold", type=float)
    parser.add_argument("--source-type", dest="source_types", action="append", choices=("doc", "docx", "web"))
    parser.add_argument("--document-id", dest="document_ids", action="append")
    parser.add_argument("--local", action="store_true", default=None)
    parser.add_argument("--local-files-only", action="store_true", default=None)
    args = parser.parse_args()
    try:
        return int(run(**vars(args))["errors"] > 0)
    except KeyboardInterrupt:
        logger.info("Поиск отменён")
        return 130
    except Exception as error:
        log_error(logger, "Контекст | ошибок: 1", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
