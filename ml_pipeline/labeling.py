"""Long-only triple-barrier labels (doc 05 section 2).

Entry reference = close of signal bar t. Barriers use ATR_14 at bar t.
Future window = bars t+1 .. t+H in the SAME session whose close time is
<= square-off. If one bar touches both barriers -> stop assumed first (label 0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LabelConfig, minutes_of_day


def _future(arr: np.ndarray, k: int) -> np.ndarray:
    out = np.full(arr.shape, np.nan)
    if k < len(arr):
        out[:-k] = arr[k:]
    return out


def triple_barrier(feats: pd.DataFrame, cfg: LabelConfig) -> pd.DataFrame:
    """Adds y (0/1), y_exit_k (bars to exit, 0 = no future bar) and y_exit_type (+1 TP, -1 SL, 0 time).

    `feats` must be sorted by (symbol, ts) and contain symbol, session, close_min,
    high, low, close, atr.
    """
    sq = minutes_of_day(cfg.square_off)
    n = len(feats)
    sym = pd.factorize(feats["symbol"])[0]
    ses = pd.factorize(feats["session"])[0]
    hi, lo = feats["high"].to_numpy(float), feats["low"].to_numpy(float)
    close = feats["close"].to_numpy(float)
    atr = feats["atr"].to_numpy(float)
    cmin = feats["close_min"].to_numpy(float)

    tp = close + cfg.tp_atr * atr
    sl = close - cfg.sl_atr * atr
    y = np.zeros(n, dtype=np.int8)
    exit_k = np.zeros(n, dtype=np.int16)
    exit_type = np.zeros(n, dtype=np.int8)
    done = np.zeros(n, dtype=bool)
    any_future = np.zeros(n, dtype=bool)

    for k in range(1, cfg.max_hold_bars + 1):
        valid = (_future(sym.astype(float), k) == sym) & (_future(ses.astype(float), k) == ses) \
                & (_future(cmin, k) <= sq)
        any_future |= valid
        fh, fl = _future(hi, k), _future(lo, k)
        hit_sl = valid & ~done & (fl <= sl)
        hit_tp = valid & ~done & (fh >= tp) & ~hit_sl        # tie -> stop first
        exit_type[hit_sl], exit_k[hit_sl] = -1, k
        exit_type[hit_tp], exit_k[hit_tp], y[hit_tp] = 1, k, 1
        done |= hit_sl | hit_tp
        # time exit: remember the last valid bar for rows still open
        still = valid & ~done
        exit_k[still] = k

    out = feats.copy()
    out["y"] = y
    out["y_exit_k"] = exit_k
    out["y_exit_type"] = exit_type
    out["y_valid"] = any_future & np.isfinite(atr) & (atr > 0)
    return out
