from src.common.logging import get_logger as _get_logger


def get_logger(name: str = "grabber"):
    return _get_logger(name)
