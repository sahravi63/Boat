"""Synthetic 1-minute NSE-like bars for tests and a dry run (no real edge implied)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_bars(n_symbols: int = 6, n_sessions: int = 60, start: str = "2025-01-01", seed: int = 7,
              momentum: float = 0.08, with_index: bool = True) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n_sessions)
    mins = np.arange(375)                                  # 09:15 .. 15:29
    u_shape = 0.6 + 1.4 * ((mins - 187) / 187) ** 2        # intraday volatility / volume smile
    idx_ret = rng.normal(0, 0.0004, (n_sessions, 375)) * u_shape
    frames = []
    for s in range(n_symbols):
        price = 200 + 1800 * rng.random()
        rows = []
        prev = 0.0
        for d, day in enumerate(days):
            price *= 1 + rng.normal(0, 0.006)              # overnight gap
            vol_day = 0.0006 * (0.6 + rng.random())
            for m in mins:
                eps = rng.normal(0, vol_day * u_shape[m])
                r = 0.7 * idx_ret[d, m] + momentum * prev + eps   # small persistence = learnable
                prev = r
                o = price
                c = price * (1 + r)
                wick = abs(rng.normal(0, vol_day * u_shape[m] * 0.6, 2))
                h, l = max(o, c) * (1 + wick[0]), min(o, c) * (1 - wick[1])
                v = rng.lognormal(8, 0.5) * u_shape[m] * (1 + 40 * abs(r))
                ts = day + pd.Timedelta(hours=9, minutes=15 + int(m))
                rows.append((ts, o, h, l, c, v))
                price = c
        f = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
        f.insert(0, "symbol", f"SYM{s:02d}")
        frames.append(f)
    stocks = pd.concat(frames, ignore_index=True)
    stocks["session"] = stocks["ts"].dt.normalize()
    idx = None
    if with_index:
        lvl = 22000 * np.cumprod(1 + idx_ret.ravel())
        ts = np.concatenate([[day + pd.Timedelta(hours=9, minutes=15 + int(m)) for m in mins] for day in days])
        o = np.r_[22000, lvl[:-1]]
        idx = pd.DataFrame({"symbol": "NIFTY50", "ts": ts, "open": o, "high": np.maximum(o, lvl) * 1.0001,
                            "low": np.minimum(o, lvl) * 0.9999, "close": lvl, "volume": 0.0})
        idx["session"] = idx["ts"].dt.normalize()
    return stocks, idx
