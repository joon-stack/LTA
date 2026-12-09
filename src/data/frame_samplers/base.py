import numpy as np

from src.data.types import FrameSamplerResult


class BaseFrameSampler:
    """Base frame sampler interface.

    Subclasses implement ``__call__`` to select frames from a scene.
    All randomness MUST use the provided ``rng`` argument.

    Different samplers take different parameters at ``__init__`` time
    (dependency injection).  The ``__call__`` signature is fixed.
    """

    def __call__(self, data_id: int, n_frames: int, rng: np.random.Generator) -> FrameSamplerResult:
        """Sample frame indices from a scene.

        Args:
            data_id: The sample index.  Used for curriculum scheduling.
            n_frames: Total number of frames in the scene.
            rng: Per-call random number generator (thread-safe).

        Returns:
            FrameSamplerResult, or None (soft ABC -- no enforcement).

        Raises:
            BadSample: If n_frames is insufficient for this sampler's requirements.
        """
        return None
