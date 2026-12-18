"""Общие точки наблюдения; без активной трассы CLI работает как раньше."""
from contextlib import contextmanager
from contextvars import ContextVar

_observer = ContextVar("rag_observer", default=None)


class EmptyObservation:
    def update(self, **values):
        pass


@contextmanager
def observing(observer):
    token = _observer.set(observer)
    try:
        yield
    finally:
        _observer.reset(token)


@contextmanager
def stage(name, **values):
    observer = _observer.get()
    if observer is None:
        yield EmptyObservation()
    else:
        with observer.stage(name, **values) as observation:
            yield observation
