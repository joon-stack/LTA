import time
from collections import defaultdict
from contextlib import contextmanager

class Stopwatch:
    _records: defaultdict[str, list[float]]
    _start_time: float

    def __init__(self):
        self.purge()

    @property
    def records(self) -> dict[str, list[float]]:
        return {k: v for k, v in self._records.items() if len(v) > 0}

    def __contains__(self, name: str) -> bool:
        if not isinstance(name, str):
            raise ValueError(f"Expected 'name' to be a string, but got {type(name)}")
        if name in self._records:
            if len(self._records[name]) > 0:
                return True
        return False
    
    def __getitem__(self, name: str) -> list[float]:
        if name not in self:
            raise KeyError(f"Record '{name}' does not exist.")
        return self._records[name]

    def reset_timer(self) -> float:
        self._start_time = time.time()
        return self._start_time
    
    def purge(self) -> float:
        self._records = defaultdict(list)
        return self.reset_timer()

    def elapsed(self) -> float:
        return time.time() - self._start_time

    def click(self, name: str, *, override: bool=False) -> float:
        elapsed = self.elapsed()
        if override and name in self:
            self._records[name][-1] = elapsed
        else:
            self._records[name].append(elapsed)
        return elapsed
    
    def get_avg_records(self) -> dict[str, float]:
        output = {k:sum(v) / len(v) for k, v in self.records.items()}
        return output
    
    @classmethod
    @contextmanager
    def measure_time(cls):
        stopwatch = cls()
        done = False

        name = "anonymous"
        def elapsed():
            if not done:
                raise RuntimeError("Cannot read elapsed before exiting the with block.")
            return stopwatch.get_avg_records()[name]

        try:
            yield elapsed
        finally:
            stopwatch.click(name)
            done = True


    

    
