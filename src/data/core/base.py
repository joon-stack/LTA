from logging import getLogger

import numpy as np
from torch.utils.data import Dataset

from src.data.core.mixins import RandomSeedMixin

logger = getLogger(__name__)


class BaseDataset(Dataset, RandomSeedMixin):
    """Abstract base dataset with deterministic per-sample seeding.

    Contract:
      - ``__getitem__(data_id)`` creates a thread-safe RNG, then delegates
        to ``get_sample(data_id, rng)``.
      - Subclasses override ``get_sample(data_id, rng)`` with their loading logic.
      - All randomness MUST use the provided ``rng`` (not global np.random).
    """

    def __init__(self, *, base_seed: int = 0):
        super().__init__()
        self.base_seed = base_seed

    def __getitem__(self, data_id: int):
        seed = self.get_seed(data_id, self.base_seed)
        rng = self.make_rng(seed)
        return self.get_sample(data_id, rng)

    def get_sample(self, data_id: int, rng: np.random.Generator):
        """Override in subclasses.  Called with a per-call RNG."""
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError
