"""Bar-level (stateless) Risk Guard vetoes from doc 07.

Stateful vetoes (cooldown, daily cap, daily loss kill-switch) live in the
backtester's portfolio loop and, later, in the live server.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import GuardConfig, LabelConfig, minutes_of_day

WARMUP_BARS = 60  # per symbol, before indicators are trusted


def static_guard_mask(feats: pd.DataFrame, guard: GuardConfig, labels: LabelConfig) -> pd.Series:
    cmin = feats["close_min"]
    ok = (cmin >= minutes_of_day(guard.window_start)) & (cmin <= minutes_of_day(guard.window_end))
    ok &= feats["atr_pct"] >= guard.min_atr_pct
    ok &= feats["range_atr"] <= guard.max_range_atr
    if guard.min_stop_pct > 0:
        ok &= labels.sl_atr * feats["atr_pct"] >= guard.min_stop_pct
    bar_no = feats.groupby("symbol").cumcount()
    ok &= bar_no >= WARMUP_BARS
    ok &= np.isfinite(feats["atr"]) & (feats["atr"] > 0)
    return ok.fillna(False)
