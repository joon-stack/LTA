"""Window-based frame sampler reproducing the xfactor-nvs JAX algorithm.

For 2-frame (stereo) mode: samples two endpoints [win_0, win_1] from a
temporal window, assigns one as ref (= ctx) and the other as tgt.  The
ref view is explicitly included in ctx (same index, loaded twice) so the
FrameSamplerResult contract is preserved without implicit conventions.

For >2-frame (multi-view) mode: samples endpoints + random interior
points, picks the most central frame as ref (= first ctx), remaining
interior + other endpoint as remaining ctx, no separate tgt.
"""

from logging import getLogger

import numpy as np

from src.data.types import BadSample, FrameSamplerResult
from src.data.frame_samplers.base import BaseFrameSampler

logger = getLogger(__name__)


class WindowFrameSampler(BaseFrameSampler):
    """Reproduces the xfactor-nvs ``_window_frame_sampler`` distribution.

    Parameters
    ----------
    n_ctx : int
        Number of context views returned (ref is always one of them).
    n_tgt : int
        Number of target views returned.
    min_window_size, max_window_size : int
        Temporal window bounds.  ``max_window_size`` is the *final* value
        after curriculum warmup.
    warmup_samples : int
        Curriculum length in **samples** (data_id units).  Set to
        ``warmup_steps * batch_size`` to match a step-based schedule.
    start_max_window_size : int | None
        Initial ``max_window_size`` before curriculum.  If ``None``, no
        curriculum -- ``max_window_size`` is used from the start.
    upweight : bool
        Gaussian bias toward larger baselines (Eq: 0.8·exp(-((w-0.7)/0.25)²)+0.2).
    gap_sigma : float | None
        If set, constrains the central interior point so its max distance
        to the endpoints ≤ (1+gap_sigma)·window_length/2.
    self_mask_prob : float
        Probability of replacing target frame(s) with a random context frame
        (self-reconstruction regularization).  xfactor-nvs uses 0.05 for 2v, 0.02 for mv.
    """

    def __init__(
        self,
        n_ctx: int,
        n_tgt: int,
        min_window_size: int | None,
        max_window_size: int,
        warmup_samples: int = 0,
        *,
        start_max_window_size: int | None = None,
        upweight: bool = False,
        gap_sigma: float | None = None,
        self_mask_prob: float = 0.05,
    ):
        self.n_ctx = n_ctx
        self.n_tgt = n_tgt
        self.n_total = n_ctx + n_tgt  # does NOT include redundant ref; ref is in ctx
        self.min_window_size = min_window_size
        self.max_window_size = max_window_size
        self.warmup_samples = warmup_samples
        self.start_max_window_size = start_max_window_size if start_max_window_size is not None else max_window_size
        self.upweight = upweight
        self.gap_sigma = gap_sigma
        self.self_mask_prob = self_mask_prob

    def __call__(self, data_id: int, n_frames: int, rng: np.random.Generator) -> FrameSamplerResult:
        num_samples = self.n_total  # frames to actually sample (ref counted once)

        # Resolve current max window via curriculum
        curr_max = self._current_max_window(data_id)

        # Effective bounds
        eff_max = min(curr_max, n_frames)
        if self.min_window_size is not None:
            eff_min = max(self.min_window_size, num_samples)
        else:
            eff_min = num_samples

        if n_frames < eff_min or eff_max < num_samples:
            raise BadSample(
                f"Scene has {n_frames} frames, need >= {eff_min}."
            )

        # --- Window length selection ---
        possible = np.arange(eff_min, eff_max + 1)
        if len(possible) == 0:
            raise BadSample(f"Empty window range [{eff_min}, {eff_max}]")

        if self.upweight:
            w = np.linspace(0, 1, len(possible))
            w = 0.8 * np.exp(-((w - 0.7) / 0.25) ** 2) + 0.2
            w = w / w.sum()
            w[-1] = 1.0 - w[:-1].sum()
            win_len = int(rng.choice(possible, p=w))
        else:
            win_len = int(rng.choice(possible))

        win_0 = int(rng.integers(0, n_frames - win_len + 1))
        win_1 = win_0 + win_len - 1

        # --- Frame selection within window ---
        if self.gap_sigma is not None and num_samples > 2:
            frames = self._sample_with_gap_sigma(rng, win_0, win_1, num_samples)
        else:
            if num_samples > 2:
                interior = rng.choice(
                    np.arange(win_0 + 1, win_1), size=num_samples - 2, replace=False
                )
                frames = np.sort(
                    np.array([win_0] + interior.tolist() + [win_1], dtype=np.int32)
                )
            else:
                frames = np.array([win_0, win_1], dtype=np.int32)

        # 50% temporal flip
        if rng.random() > 0.5:
            frames = np.flip(frames).copy()

        # --- Assign ref / ctx / tgt ---
        # ref = the frame closest to the midpoint (most central).
        # ref is ALSO included in ctx (loaded twice -- cheap, preserves generality).
        mid = (win_0 + win_1) / 2.0
        ref_pos = int(np.argmin(np.abs(frames - mid)))
        ref_frame_tid = int(frames[ref_pos])

        # ctx = ref + (n_ctx - 1) random others; tgt = remaining.
        # Shuffle so target is a uniformly random non-ref frame
        # (matches xfactor-nvs proximity_permutation + random permute).
        others = [int(frames[i]) for i in range(len(frames)) if i != ref_pos]
        rng.shuffle(others)
        ctx_frame_tids = [ref_frame_tid] + others[: self.n_ctx - 1]
        tgt_frame_tids = others[self.n_ctx - 1 :]

        # Self-mask: replace target with a random context frame (self-reconstruction).
        if self.self_mask_prob > 0 and rng.random() < self.self_mask_prob:
            tgt_frame_tids = [int(rng.choice(ctx_frame_tids)) for _ in tgt_frame_tids]

        return FrameSamplerResult(
            ref_frame_tid=ref_frame_tid,
            ctx_frame_tids=ctx_frame_tids,
            tgt_frame_tids=tgt_frame_tids,
            window=(win_0, win_1),
        )

    def _current_max_window(self, data_id: int) -> int:
        if self.warmup_samples <= 0 or self.start_max_window_size == self.max_window_size:
            return self.max_window_size
        frac = min(data_id / self.warmup_samples, 1.0)
        return int(
            self.start_max_window_size
            + frac * (self.max_window_size - self.start_max_window_size)
        )

    def _sample_with_gap_sigma(
        self, rng: np.random.Generator, win_0: int, win_1: int, num_samples: int
    ) -> np.ndarray:
        """Sample with constrained central point (gap_sigma)."""
        alpha = 1.0 + self.gap_sigma
        spread = win_1 - win_0
        n_interior = num_samples - 2

        if n_interior == 0:
            return np.array([win_0, win_1], dtype=np.int32)

        low = int(np.ceil(win_1 - alpha * spread / 2))
        high = int(np.floor(win_0 + alpha * spread / 2))

        if high < low:
            pool = np.arange(win_0 + 1, win_1)
            x_central = pool[len(pool) // 2 : len(pool) // 2 + 1]
        else:
            x_central = rng.choice(
                np.arange(low, high + 1), size=1, replace=False
            )

        remaining_pool = np.setdiff1d(np.arange(win_0 + 1, win_1), x_central)
        if n_interior > 1:
            remaining = rng.choice(
                remaining_pool, size=n_interior - 1, replace=False
            )
        else:
            remaining = np.array([], dtype=np.int32)

        interior = np.sort(np.concatenate([x_central, remaining]))
        return np.concatenate([[win_0], interior, [win_1]]).astype(np.int32)
