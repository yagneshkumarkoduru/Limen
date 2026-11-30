"""Stream containers shared by the runner and every method.

A :class:`StreamSet` holds K conditions of the same window timeline (same
trials, same window grid), so stateful methods can advance all conditions
and all thresholds together, one window at a time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass
class StreamSet:
    probs: NDArray[np.float32]  # [K, T, n_cls] plain (all-channel) probabilities
    feat: NDArray[np.float32]  # [K, T, C, F] raw (unstandardized) features
    qual: NDArray[np.float32]  # [K, T, C, Q]
    wq: NDArray[np.float32]  # [K, T, 1]
    label: NDArray[np.int64]  # [T]
    trial: NDArray[np.int64]  # [T]
    t_end: NDArray[np.float32]  # [T] seconds since trial start
    post: NDArray[np.bool_]  # [K, T] window starts after fault onset
    fmask: NDArray[np.bool_]  # [K, T, C] ground-truth faulted channels (analysis only)
    model: Any = None  # classifier, for methods that re-query with a channel mask
    extra: dict = field(default_factory=dict)

    @property
    def K(self) -> int:
        return self.probs.shape[0]

    @property
    def T(self) -> int:
        return self.probs.shape[1]

    def correct(self) -> NDArray[np.bool_]:
        return self.probs.argmax(-1) == self.label[None, :]


@dataclass
class CalibContext:
    """Everything a method may use to fit itself (never the test subject's test reps)."""

    streams: list[StreamSet]  # one per calibration subject, K=2: [clean, augmented faults]
    n_classes: int
    n_channels: int
    fs: float
    dataset: str
    seed: int
    shot: int
    target_shot: StreamSet | None = None  # test subject's k-shot clean reps (labels allowed), None at k=0
