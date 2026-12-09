import numpy as np


class RandomSeedMixin:
    def get_seed(self, *entropy) -> int:
        ss = np.random.SeedSequence([s & 0xFFFFFFFF for s in (*entropy, 77291, 83821, 10093)])
        return int(ss.generate_state(1)[0])

    def make_rng(self, *entropy) -> np.random.Generator:
        """Create a thread-safe per-call RNG from the given entropy."""
        ss = np.random.SeedSequence([s & 0xFFFFFFFF for s in (*entropy, 32432, 4325, 30322)])
        return np.random.Generator(np.random.PCG64(ss))
