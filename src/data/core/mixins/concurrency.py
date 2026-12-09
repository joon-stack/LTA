from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")

class ConcurrencyMixin:
    """Mixin that provides fork-safe concurrent execution via a lazily-initialized thread pool."""

    def init_concurrent(self, max_workers: int = 4):
        self._max_workers = max_workers

    def run_concurrent(self, tasks: Iterable[Callable[[], T]]) -> list[T]:
        if not hasattr(self, '_executor'):
            self._executor = ThreadPoolExecutor(max_workers=self._max_workers)
        futures = [self._executor.submit(fn) for fn in tasks]
        return [f.result() for f in futures]

    def iter_concurrent(self, tasks: Iterable[Callable[[], T]]) -> Iterable[tuple[int, T]]:
        """Yields (index, result) in completion order."""
        if not hasattr(self, '_executor'):
            self._executor = ThreadPoolExecutor(max_workers=self._max_workers)
        future_to_idx = {}
        for i, fn in enumerate(tasks):
            future_to_idx[self._executor.submit(fn)] = i
        for f in as_completed(future_to_idx):
            yield future_to_idx[f], f.result()