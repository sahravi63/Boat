"""Stage 1 (doc 08) zero look-ahead audit + live-buffer parity for the feature engine."""
import numpy as np
import pandas as pd
import pytest

from ml_pipeline.config import FeatureConfig
from ml_pipeline.data_loader import resample
from ml_pipeline.features import SPEC_FEATURES, EXTRA_FEATURES, compute_symbol_features, required_history_sessions
from ml_pipeline.synthetic import make_bars

COLS = SPEC_FEATURES + EXTRA_FEATURES


@pytest.fixture(scope="module")
def bars():
    stocks, _ = make_bars(n_symbols=1, n_sessions=20, seed=3)
    return stocks


@pytest.mark.parametrize("tf", [1, 5])
@pytest.mark.parametrize("t", [300, 777])
def test_future_mutation_does_not_change_past_features(bars, tf, t):
    g = resample(bars, tf).reset_index(drop=True)
    base = compute_symbol_features(g, FeatureConfig(), tf)
    rng = np.random.default_rng(0)
    mut = g.copy()
    k = slice(t + 1, None)
    n = len(mut) - t - 1
    for c in ("open", "high", "low", "close"):
        mut.loc[mut.index[k], c] = mut[c].iloc[k].to_numpy() * rng.uniform(0.8, 1.2, n)
    mut.loc[mut.index[k], "high"] = mut[["open", "high", "low", "close"]].iloc[k].max(axis=1)
    mut.loc[mut.index[k], "low"] = mut[["open", "high", "low", "close"]].iloc[k].min(axis=1)
    mut.loc[mut.index[k], "volume"] = rng.uniform(1, 1e6, n)
    after = compute_symbol_features(mut, FeatureConfig(), tf)
    a = base.loc[:t, COLS].to_numpy(float)
    b = after.loc[:t, COLS].to_numpy(float)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)]), "feature at or before t changed -> leakage"


@pytest.mark.parametrize("tf", [1, 5])
def test_short_buffer_matches_full_history(bars, tf):
    """A live buffer holding only the last N sessions must reproduce the full-history features."""
    g = resample(bars, tf).reset_index(drop=True)
    full = compute_symbol_features(g, FeatureConfig(), tf)
    keep = np.sort(g["session"].unique())[-required_history_sessions():]
    # buffer must also cover the EMA/ATR warm-up; on 1m bars 11 sessions >> 400 bars
    short_g = g[g["session"].isin(keep)].reset_index(drop=True)
    if len(short_g) < FeatureConfig().warmup_bars:
        short_g = g.iloc[-FeatureConfig().warmup_bars:].reset_index(drop=True)
    short = compute_symbol_features(short_g, FeatureConfig(), tf)
    a = full[COLS].iloc[-1].to_numpy(float)
    b = short[COLS].iloc[-1].to_numpy(float)
    assert np.allclose(a, b, atol=1e-6, rtol=0, equal_nan=True), dict(zip(COLS, np.abs(a - b)))


def test_orb_unavailable_before_range_closes(bars):
    g = resample(bars, 5).reset_index(drop=True)
    f = compute_symbol_features(g, FeatureConfig(), 5)
    t = pd.to_datetime(f["ts"]).dt.strftime("%H:%M")
    assert f.loc[t < "09:25", "orb_15m_breakout"].isna().all()
    assert f.loc[t == "09:25", "orb_15m_breakout"].notna().all()
