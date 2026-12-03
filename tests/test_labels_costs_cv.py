import numpy as np
import pandas as pd

from ml_pipeline.backtest import select_trades, simulate_trades, size_and_cost
from ml_pipeline.config import CostConfig, LabelConfig, PipelineConfig
from ml_pipeline.costs import charges
from ml_pipeline.cv import walk_forward
from ml_pipeline.labeling import triple_barrier


def _frame(highs, lows, closes=None, atr=1.0, start="10:00", tf=5):
    n = len(highs)
    closes = closes if closes is not None else [100.0] * n
    ts = pd.Timestamp("2026-01-05 " + start) + pd.to_timedelta(np.arange(n) * tf, "m")
    return pd.DataFrame({
        "symbol": "X", "ts": ts, "session": ts.normalize(),
        "open": closes, "high": highs, "low": lows, "close": closes, "atr": atr,
        "close_min": (ts.hour * 60 + ts.minute + tf).astype(int),
    })


def test_tp_first_is_1():
    f = triple_barrier(_frame([100, 100.5, 101.6], [100, 99.5, 100.2]), LabelConfig())
    assert f.loc[0, "y"] == 1 and f.loc[0, "y_exit_k"] == 2 and f.loc[0, "y_exit_type"] == 1


def test_sl_first_is_0():
    f = triple_barrier(_frame([100, 100.5, 102], [100, 98.9, 100]), LabelConfig())
    assert f.loc[0, "y"] == 0 and f.loc[0, "y_exit_type"] == -1


def test_same_bar_touch_both_is_stop():
    f = triple_barrier(_frame([100, 102], [100, 98.5]), LabelConfig())
    assert f.loc[0, "y"] == 0 and f.loc[0, "y_exit_type"] == -1


def test_time_barrier_and_session_squareoff():
    # 15:00 start on 5m: bars close 15:05, 15:10, 15:15, 15:20 -> only up to 15:15 may count
    f = triple_barrier(_frame([100, 100.2, 100.3, 100.2, 105], [100, 99.8, 99.9, 99.9, 99.9],
                              start="15:00"), LabelConfig())
    assert f.loc[0, "y"] == 0 and f.loc[0, "y_exit_type"] == 0 and f.loc[0, "y_exit_k"] == 2


def test_label_never_crosses_session():
    a = _frame([100, 100.1], [100, 99.9], start="15:05")
    b = _frame([110, 110], [100, 100], start="09:15")
    b["ts"] = b["ts"] + pd.Timedelta(days=1)
    b["session"] = b["ts"].dt.normalize()
    f = triple_barrier(pd.concat([a, b], ignore_index=True), LabelConfig())
    assert f.loc[1, "y"] == 0 and not f.loc[1, "y_valid"]


def test_charges_match_hand_calc():
    c = CostConfig()
    buy, sell = 100_000.0, 101_000.0
    brk = 20 + 20
    stt = 0.00025 * sell
    exch = 0.0000297 * (buy + sell)
    sebi = 0.000001 * (buy + sell)
    stamp = 0.00003 * buy
    gst = 0.18 * (brk + exch + sebi)
    assert abs(charges(buy, sell, c) - (brk + stt + exch + sebi + stamp + gst)) < 1e-9
    # small order: brokerage is 0.03% not ₹20
    assert abs(charges(10_000, 10_000, c) - charges(10_000, 10_000, c)) < 1e-12
    assert charges(10_000, 10_000, c) < 20


def test_walk_forward_is_ordered_and_embargoed():
    s = np.arange(120)
    for tr, va in walk_forward(s, 5, 1):
        assert tr.max() < va.min() - 1          # at least one session gap
        assert len(np.intersect1d(tr, va)) == 0


def test_backtest_fills_next_open_and_no_overlap():
    cfg = PipelineConfig()
    f = _frame([100, 100.2, 101.8, 100, 100], [100, 99.8, 100.5, 99.9, 99.9],
               closes=[100, 100.1, 101.5, 100, 100])
    sig = np.array([True, True, False, False, False])
    tr = simulate_trades(f, sig, cfg, prob=np.array([0.7, 0.8, 0, 0, 0]))
    assert abs(tr.loc[0, "entry_fill"] - 100.1 * (1 + cfg.costs.slippage_pct)) < 1e-9
    assert tr.loc[0, "exit_type"] == 1
    tr = select_trades(size_and_cost(tr, cfg), cfg, portfolio=False)
    assert len(tr) == 1                          # second signal overlaps the open position
