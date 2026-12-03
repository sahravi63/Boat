"""Session-based expanding-window walk-forward splits with embargo (doc 05 section 4).

Splits are made on whole trading sessions, never on rows, so the same
timestamp across symbols never sits on both sides of a split. Labels never
cross a session boundary, so dropping `embargo_sessions` (>= 1) sessions
between train and validation removes any overlap of barrier windows
(1 session = 75 bars on 5m / 375 bars on 1m, well above the 20-bar minimum).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def holdout_split(sessions: pd.Series, holdout_frac: float) -> tuple[np.ndarray, np.ndarray]:
    uniq = np.sort(sessions.unique())
    cut = int(round(len(uniq) * (1 - holdout_frac)))
    return uniq[:cut], uniq[cut:]


def walk_forward(sessions_sorted: np.ndarray, n_splits: int, embargo_sessions: int):
    """Yield (train_sessions, val_sessions). Block 0 is train-only; blocks 1..n are validated in turn."""
    blocks = np.array_split(sessions_sorted, n_splits + 1)
    for i in range(1, n_splits + 1):
        train = np.concatenate(blocks[:i])
        if embargo_sessions > 0:
            train = train[:-embargo_sessions]
        yield train, blocks[i]
