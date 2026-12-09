from logging import getLogger
from typing import Any

import numpy as np

from src.data.core.base import BaseDataset

logger = getLogger(__name__)


class DatasetComposer(BaseDataset):
    """Mix multiple datasets with weighted random sampling.

    ``__getitem__`` is inherited from :class:`BaseDataset` (creates an RNG,
    then calls ``get_sample``).  ``get_sample`` selects a dataset and
    forwards to the inner dataset's ``get_sample`` -- no re-seeding.

    Args:
        datasets:  Mapping of *name* -> dataset instance.
        weights:   Mapping of *name* -> relative weight (normalised internally).
                   Missing keys default to 1.0.  ``None`` means all equal.
        base_seed: Seed for deterministic dataset selection + inner sampling.
    """

    def __init__(
        self,
        datasets: dict[str, BaseDataset],
        weights: dict[str, float] | None = None,
        base_seed: int = 0,
    ):
        super().__init__(base_seed=base_seed)

        self._names: list[str] = list(datasets.keys())
        self._datasets: list[BaseDataset] = [datasets[n] for n in self._names]

        if weights is None:
            weights = {}
        total = sum(weights.get(n, 1.0) for n in self._names)
        self._weights = np.array(
            [weights.get(n, 1.0) / total for n in self._names], dtype=np.float64
        )

        logger.info(
            f"DatasetComposer: {len(self._names)} datasets, "
            f"weights={dict(zip(self._names, self._weights.tolist()))}"
        )

    def get_sample(self, data_id: int, rng: np.random.Generator) -> Any:
        idx = int(rng.choice(len(self._datasets), p=self._weights))
        return self._datasets[idx].get_sample(data_id, rng)
