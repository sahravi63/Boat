"""Strictly causal, scale-invariant features (doc 05 section 3).

Every value at bar t uses only bars <= t. Recursive indicators (EMA, Wilder
ATR/RSI) forget their seed geometrically, so a live buffer holding
`required_history_sessions()` sessions reproduces these values to < 1e-6
(tested in tests/test_features.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FeatureConfig, minutes_of_day

SPEC_FEATURES = [
    "ret_1", "ret_3", "ret_5",
    "ema9_dist", "ema21_dist", "ema_cross_norm",
    "vwap_zscore", "vwap_reclaim_flag",
    "rsi_7", "rsi_14",
    "atr_pct", "rel_volume_20",
    "body_ratio", "upper_wick_ratio",
    "mins_since_open", "orb_15m_breakout",
]
EXTRA_FEATURES = [
    "rel_volume_tod",      # volume vs same time-of-day over prior 10 sessions (removes intraday U-shape)
    "day_range_pos",       # where close sits in today's high-low range so far
    "gap_atr",             # today's open vs yesterday's close, in ATRs
    "ret_since_open_atr",  # move since 09:15 open, in ATRs
]
INDEX_FEATURES = [
    "idx_ret_since_open",  # Nifty % move since open (market direction filter from backtest notes)
    "idx_ema21_dist",
    "idx_ret_5",
    "rel_strength_open",   # stock move since open minus Nifty move since open
]
TOD_LOOKBACK_SESSIONS = 10
# internal columns kept for labelling / guard / backtest (not model inputs)
AUX = ["atr", "range_atr", "close_min"]


def required_history_sessions() -> int:
    return TOD_LOOKBACK_SESSIONS + 1


def feature_list(cfg: FeatureConfig, with_index: bool) -> list[str]:
    cols = SPEC_FEATURES + EXTRA_FEATURES
    if cfg.use_index_context and with_index:
        cols = cols + INDEX_FEATURES
    return cols


def _ema(x: pd.Series, span: int) -> pd.Series:
    return x.ewm(span=span, adjust=False).mean()


def _wilder(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(alpha=1.0 / n, adjust=False).mean()


def _rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = _wilder(d.clip(lower=0).fillna(0.0), n)
    dn = _wilder((-d).clip(lower=0).fillna(0.0), n)
    rs = up / dn.replace(0.0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    return rsi.where(dn > 0, 100.0).where(up + dn > 0, 50.0)


def _safe_div(a, b):
    b = np.where(np.abs(b) > 0, b, np.nan)
    return a / b


def compute_symbol_features(g: pd.DataFrame, cfg: FeatureConfig, tf_minutes: int) -> pd.DataFrame:
    """Features for ONE symbol. `g` sorted by ts with columns ts, session, open, high, low, close, volume."""
    g = g.sort_values("ts").reset_index(drop=True)
    o, h, l, c, v = (g[k].astype("float64") for k in ("open", "high", "low", "close", "volume"))
    sess = g["session"]
    new_sess = sess.ne(sess.shift())
    prev_c_same = c.shift().where(~new_sess)            # intraday-only previous close

    # --- volatility (intraday true range; overnight gaps excluded from ATR) ---
    tr = pd.concat([h - l, (h - prev_c_same).abs(), (l - prev_c_same).abs()], axis=1).max(axis=1)
    atr = _wilder(tr, cfg.atr_period)

    out = pd.DataFrame({"symbol": g["symbol"].values, "ts": g["ts"].values, "session": sess.values})
    for k in (1, 3, 5):
        out[f"ret_{k}"] = c / c.shift(k) - 1.0

    ema_f, ema_s = _ema(c, cfg.ema_fast), _ema(c, cfg.ema_slow)
    out["ema9_dist"] = (c - ema_f) / c
    out["ema21_dist"] = (c - ema_s) / c
    out["ema_cross_norm"] = _safe_div(ema_f - ema_s, atr)

    # --- session VWAP ---
    tp = (h + l + c) / 3.0
    cum_pv = (tp * v).groupby(sess).cumsum()
    cum_v = v.groupby(sess).cumsum()
    vwap = pd.Series(_safe_div(cum_pv.values, cum_v.values), index=g.index)
    out["vwap_zscore"] = _safe_div(c - vwap, atr)
    above = (c > vwap).astype(float).where(vwap.notna())
    cross = ((above == 1) & (above.groupby(sess).shift() == 0)).astype(float)
    out["vwap_reclaim_flag"] = (
        cross.groupby(sess).rolling(cfg.vwap_reclaim_lookback, min_periods=1).max()
        .reset_index(level=0, drop=True).sort_index()
    )

    out["rsi_7"] = _rsi(c, cfg.rsi_fast)
    out["rsi_14"] = _rsi(c, cfg.rsi_slow)
    out["atr_pct"] = atr / c
    out["rel_volume_20"] = _safe_div(v, v.rolling(cfg.rel_volume_window, min_periods=cfg.rel_volume_window).mean())

    rng = h - l
    out["body_ratio"] = np.where(rng > 0, (c - o) / rng.where(rng > 0, 1.0), 0.0)
    out["upper_wick_ratio"] = np.where(rng > 0, (h - np.maximum(o, c)) / rng.where(rng > 0, 1.0), 0.0)

    open_min = minutes_of_day(cfg.session_open)
    start_min = g["ts"].dt.hour * 60 + g["ts"].dt.minute
    out["mins_since_open"] = (start_min - open_min + tf_minutes).astype(float)   # at bar close

    # --- opening range (bars starting before orb_end); known once the last OR bar has closed ---
    orb_end = minutes_of_day(cfg.orb_end)
    in_or = start_min < orb_end
    orh = h.where(in_or).groupby(sess).cummax().groupby(sess).ffill()
    orl = l.where(in_or).groupby(sess).cummin().groupby(sess).ffill()
    ready = (start_min + tf_minutes) >= orb_end
    orh, orl = orh.where(ready), orl.where(ready)
    orb = np.where(c > orh, (c - orh) / atr, np.where(c < orl, (c - orl) / atr, 0.0))
    out["orb_15m_breakout"] = np.where(orh.notna() & atr.gt(0), orb, np.nan)

    # --- extras ---
    slot = (start_min - open_min) // tf_minutes
    vol_tod = v.groupby(slot).transform(
        lambda s: s.shift(1).rolling(TOD_LOOKBACK_SESSIONS, min_periods=5).mean())
    out["rel_volume_tod"] = _safe_div(v, vol_tod)
    day_hi, day_lo = h.groupby(sess).cummax(), l.groupby(sess).cummin()
    out["day_range_pos"] = np.where(day_hi > day_lo, (c - day_lo) / (day_hi - day_lo).where(day_hi > day_lo, 1.0), 0.5)
    sess_open = o.groupby(sess).transform("first")
    prev_close = c.shift().where(new_sess).groupby(sess).transform("first")
    out["gap_atr"] = _safe_div(sess_open - prev_close, atr)
    out["ret_since_open_atr"] = _safe_div(c - sess_open, atr)
    out["_ret_since_open"] = c / sess_open - 1.0

    # --- aux (not model inputs) ---
    out["atr"] = atr
    out["range_atr"] = _safe_div(rng, atr)
    out["close_min"] = (start_min + tf_minutes).astype(int)    # minute-of-day at bar close
    for k in ("open", "high", "low", "close", "volume"):
        out[k] = g[k].values
    return out


def compute_index_features(idx: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    idx = idx.sort_values("ts").reset_index(drop=True)
    c, sess = idx["close"].astype("float64"), idx["session"]
    sess_open = idx["open"].groupby(sess).transform("first")
    return pd.DataFrame({
        "ts": idx["ts"].values,
        "idx_ret_since_open": (c / sess_open - 1.0).values,
        "idx_ema21_dist": ((c - _ema(c, cfg.ema_slow)) / c).values,
        "idx_ret_5": (c / c.shift(5) - 1.0).values,
    })


def build_features(stocks: pd.DataFrame, index_df: pd.DataFrame | None,
                   cfg: FeatureConfig, tf_minutes: int, verbose: bool = True) -> pd.DataFrame:
    parts = []
    for i, (_, g) in enumerate(stocks.groupby("symbol", sort=True)):
        parts.append(compute_symbol_features(g, cfg, tf_minutes))
        if verbose and (i + 1) % 25 == 0:
            print(f"  features: {i + 1} symbols")
    feats = pd.concat(parts, ignore_index=True)
    if cfg.use_index_context and index_df is not None and len(index_df):
        ix = compute_index_features(index_df, cfg)
        feats = feats.merge(ix, on="ts", how="left")
        feats["rel_strength_open"] = feats["_ret_since_open"] - feats["idx_ret_since_open"]
    feats = feats.drop(columns=["_ret_since_open"])
    num = feats.select_dtypes("float64").columns.difference(["open", "high", "low", "close", "atr"])
    feats[num] = feats[num].astype("float32")
    return feats
