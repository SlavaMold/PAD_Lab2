import argparse
import sys
from pathlib import Path
from time import perf_counter

# При запуске файла напрямую Python видит src/, но не корень проекта.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.logging import get_logger, log_error

logger = get_logger("pipeline")


def retrieve_context(args, method=None, parameters=None):
    from src.retriever.run_retrieval import run
    return run(
        args.query or "Как приготовить курицу с овощами?", args.retrieval_config,
        vectorstore_config=args.vectorstore_config, embeddings_config=args.embeddings_config,
        reranking_config=args.reranking_config, method=args.retrieval_method or method,
        parameters=parameters if args.retrieval_method in (None, method) else None,
        chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap,
        candidate_k=args.candidate_k, context_k=args.context_k, no_rerank=args.no_rerank,
        local=args.vectorstore_local, local_files_only=args.embedding_local_files_only,
    )


def generate_answer(args, retrieval_result=None):
    from src.generation.run_generation import run, display_answer
    report = run(
        args.query, args.generation_config, retrieval_result=retrieval_result,
        input_path=args.retrieval_input, retrieval_config=args.retrieval_config,
        vectorstore_config=args.vectorstore_config, embeddings_config=args.embeddings_config,
        reranking_config=args.reranking_config, method=args.retrieval_method,
        chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap,
        candidate_k=args.candidate_k, context_k=args.context_k, no_rerank=args.no_rerank,
        local=args.vectorstore_local, local_files_only=args.embedding_local_files_only,
    )
    display_answer(report)
    return report


def main() -> int:
    from src.chinking.config import METHOD_CHOICES

    parser = argparse.ArgumentParser(description="Подготовка данных, Qdrant, retrieval, Qwen3.5 и эксперименты")
    parser.add_argument("--skip-grabber", action="store_true", help="Использовать уже собранные документы")
    parser.add_argument("--local-only", action="store_true", help="Собирать только локальные DOC/DOCX")
    parser.add_argument("--sources-config", default="config/sources.yaml")
    parser.add_argument("--preprocessing-config", default="config/preprocessing.yaml")
    parser.add_argument("--registry", default="registry.json")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--chunk-only", action="store_true", help="Только разбиение готового корпуса")
    modes.add_argument("--skip-chunking", action="store_true", help="Завершить после preprocessing")
    modes.add_argument("--embeddings-only", action="store_true", help="Векторизация готовых чанков и индексация")
    modes.add_argument("--index-only", action="store_true", help="Только загрузка готовых embeddings в Qdrant")
    modes.add_argument("--retrieval-only", action="store_true", help="Поиск, reranker и контекст из готовой БД")
    modes.add_argument("--evaluate-only", action="store_true", help="Сравнение Top-K, reranker и фильтров")
    modes.add_argument("--generation-only", action="store_true", help="Ответ Qwen3.5 из готовой БД или сохранённого контекста")
    parser.add_argument("--chunking-method", choices=METHOD_CHOICES, help="Способ разбиения; без флага — меню")
    parser.add_argument("--chunking-config", default="config/chunking.yaml")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--skip-embeddings", action="store_true", help="Завершить после chunking")
    parser.add_argument("--embeddings-config", default="config/embeddings.yaml")
    parser.add_argument("--embedding-method", choices=METHOD_CHOICES, default="all", help="Для --embeddings-only")
    parser.add_argument("--embedding-input", action="append", help="Файл chunks.jsonl для --embeddings-only")
    parser.add_argument("--embedding-device", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--embedding-batch-size", type=int)
    parser.add_argument("--embedding-local-files-only", action="store_true", default=None)
    parser.add_argument("--skip-vectorstore", action="store_true", help="Завершить после embeddings")
    parser.add_argument("--vectorstore-config", default="config/qdrant.yaml")
    parser.add_argument("--vectorstore-local", action="store_true", default=None, help="Qdrant без Docker")
    parser.add_argument("--index-method", choices=METHOD_CHOICES, default="all", help="Для --index-only")
    parser.add_argument("--index-input", action="append", help="Каталог embeddings для --index-only")
    parser.add_argument("--reindex", action="store_true", help="Повторная загрузка даже неизменившегося набора")
    parser.add_argument("--query", help="После индексации найти контекст и получить ответ Qwen3.5")
    parser.add_argument("--generation-config", default="config/generation.yaml")
    parser.add_argument("--skip-generation", action="store_true", help="Для --query сохранить только контекст")
    parser.add_argument("--retrieval-input", help="Готовый retrieval_result.json; только с --generation-only")
    parser.add_argument("--retrieval-config", default="config/retrieval.yaml")
    parser.add_argument("--reranking-config", default="config/reranking.yaml")
    parser.add_argument("--evaluation-config", default="config/evaluation.yaml")
    parser.add_argument("--retrieval-method", choices=[m for m in METHOD_CHOICES if m != "all"])
    parser.add_argument("--candidate-k", type=int)
    parser.add_argument("--context-k", type=int)
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()
    if args.embeddings_only and args.skip_embeddings:
        parser.error("--embeddings-only несовместим с --skip-embeddings")
    if args.index_only and args.skip_vectorstore:
        parser.error("--index-only несовместим с --skip-vectorstore")
    if args.retrieval_input and not args.generation_only:
        parser.error("--retrieval-input используется с --generation-only")
    if args.generation_only and (args.skip_generation or not (args.query or args.retrieval_input)):
        parser.error("--generation-only требует --query или --retrieval-input и совместимую генерацию")
    started = perf_counter()
    errors = 0
    if args.retrieval_only or args.evaluate_only or args.generation_only:
        try:
            if args.generation_only:
                errors = generate_answer(args)["errors"]
            elif args.retrieval_only:
                errors = retrieve_context(args)["errors"]
            else:
                from src.evaluation.run_experiments import run as evaluate
                errors = evaluate(args.evaluation_config, vectorstore_config=args.vectorstore_config,
                                  embeddings_config=args.embeddings_config, reranking_config=args.reranking_config,
                                  retrieval_config_path=args.retrieval_config, no_rerank=args.no_rerank,
                                  local=args.vectorstore_local, local_files_only=args.embedding_local_files_only)["errors"]
        except KeyboardInterrupt:
            logger.info("Операция отменена")
            return 130
        except Exception as error:
            errors += 1
            log_error(logger, "Поиск/ответ/эксперимент", error)
        logger.info("Завершено | %.1f с | ошибок: %d", perf_counter() - started, errors)
        return int(errors > 0)
    try:
        corpus_path = None
        preprocessing_errors = 0
        if not args.chunk_only and not args.embeddings_only and not args.index_only:
            if not args.skip_grabber:
                from src.grabber.run_grabber import run as grab
                errors += grab(args.sources_config, args.registry, args.local_only)["errors"]
            from src.preprocessing.run_preprocessing import load_config, run as preprocess
            from src.common.paths import project_path
            preprocessing_errors = preprocess(args.registry, args.preprocessing_config)["errors"]
            errors += preprocessing_errors
            corpus_path = project_path(load_config(args.preprocessing_config)["output_dir"]) / "documents.jsonl"
        chunk_result = None
        if not args.skip_chunking and not args.embeddings_only and not args.index_only:
            if preprocessing_errors:
                logger.warning("Разбиение пропущено | ошибки preprocessing")
            else:
                from src.chinking.run_chunking import run as chunk
                chunk_result = chunk(
                    args.chunking_method, args.chunking_config,
                    input_path=corpus_path, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap,
                )
                errors += chunk_result["errors"]
        embedding_paths = args.embedding_input if args.embeddings_only else (
            [item["path"] for item in chunk_result["results"]] if chunk_result else []
        )
        should_embed = not args.index_only and (args.embeddings_only or (
            not args.chunk_only and not args.skip_embeddings and chunk_result and chunk_result["methods"] > 0
        ))
        embedding_result = None
        if should_embed:
            from src.embeddings.run_embeddings import run as embed
            embedding_result = embed(
                args.embedding_method, args.embeddings_config, input_paths=embedding_paths,
                device=args.embedding_device, batch_size=args.embedding_batch_size,
                local_files_only=args.embedding_local_files_only,
            )
            errors += embedding_result["errors"]
        if not args.skip_vectorstore:
            index_paths = args.index_input if args.index_only else (
                [item["path"] for item in embedding_result.get("results", []) if "error" not in item]
                if embedding_result and not embedding_result["errors"] else []
            )
            if args.index_only or index_paths:
                from src.vectorstore.run_indexing import run as index
                errors += index(
                    args.index_method, args.vectorstore_config, input_paths=index_paths,
                    rebuild=args.reindex, local=args.vectorstore_local,
                )["errors"]
            elif embedding_result and embedding_result["errors"]:
                logger.warning("Индексация пропущена | ошибки embeddings")
        if args.query:
            if errors:
                logger.warning("Поиск пропущен | ошибки предыдущих этапов")
            else:
                method = args.chunking_method if args.chunking_method != "all" else None
                parameters = None
                current = (chunk_result or embedding_result or {}).get("results", [])
                if len(current) == 1:
                    method = current[0].get("method", method)
                    parameters = current[0].get("parameters")
                retrieval = retrieve_context(args, method, parameters)
                errors += retrieval["errors"]
                if not errors and not args.skip_generation:
                    errors += generate_answer(args, retrieval)["errors"]
    except KeyboardInterrupt:
        logger.info("Операция отменена")
        return 130
    except Exception as error:
        errors += 1
        log_error(logger, "Запуск", error)
    logger.info("Завершено | %.1f с | ошибок: %d", perf_counter() - started, errors)
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
