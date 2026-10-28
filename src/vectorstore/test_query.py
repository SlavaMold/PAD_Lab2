"""Проверочный запрос к Qdrant; найденные тексты сохраняются в query_result.json."""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.chinking.config import STRATEGIES
from src.common.logging import get_logger, log_error
from src.vectorstore.search import run_query

logger = get_logger("vectorstore")
DEFAULT_QUERY = "Как приготовить курицу с овощами?"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default=DEFAULT_QUERY, help="Вопрос для семантического поиска")
    parser.add_argument("--config", dest="config_path", default="config/qdrant.yaml")
    parser.add_argument("--embeddings-config", default="config/embeddings.yaml")
    parser.add_argument("--method", choices=STRATEGIES)
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--score-threshold", type=float)
    parser.add_argument("--document-id")
    parser.add_argument("--source-type", choices=("doc", "docx", "web"))
    parser.add_argument("--local", action="store_true", default=None)
    parser.add_argument("--local-files-only", action="store_true", default=None)
    args = parser.parse_args()
    try:
        return int(run_query(**vars(args))["errors"] > 0)
    except KeyboardInterrupt:
        logger.info("Запрос отменён")
        return 130
    except Exception as error:
        log_error(logger, "Запрос | ошибок: 1", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
