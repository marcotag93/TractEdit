"""Subsample visible original streamline IDs for display."""

import numpy as np


def sample_render_ids(ids: np.ndarray, stride: int, skip_percent: int) -> np.ndarray:
    if skip_percent <= 0:
        return ids[:: max(1, stride)]
    if skip_percent >= 100:
        return ids[:0]
    keep = 100 - skip_percent
    if 100 % keep == 0:
        return ids[:: 100 // keep]
    count = (len(ids) * keep + 99) // 100
    positions = np.arange(count, dtype=np.int64) * 100 // keep
    return ids[positions]
