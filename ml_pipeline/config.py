"""Single source of truth for every tunable number in the pipeline.

The same config object is saved inside the model artifact so the live
inference server (Phase 3) rebuilds features with identical parameters.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import time


@dataclass
class FeatureConfig:
    ema_fast: int = 9
    ema_slow: int = 21
    rsi_fast: int = 7
    rsi_slow: int = 14
    atr_period: int = 14
    rel_volume_window: int = 20
    vwap_reclaim_lookback: int = 3
    orb_end: str = "09:30"          # opening range = bars starting 09:15 .. before 09:30
    session_open: str = "09:15"
    # Live ring buffer must hold at least this many closed bars so recursive
    # indicators (EMA / Wilder ATR / RSI) match the offline values to < 1e-6.
    warmup_bars: int = 400
    use_index_context: bool = True  # adds Nifty-relative features when an index file is supplied


@dataclass
class LabelConfig:
    tp_atr: float = 1.5             # take-profit = entry + 1.5 ATR
    sl_atr: float = 1.0             # stop       = entry - 1.0 ATR
    max_hold_bars: int = 15         # vertical barrier
    square_off: str = "15:15"       # labels / trades never run past this (IST)


@dataclass
class GuardConfig:
    """Deterministic Risk Guard (doc 07). Training rows are restricted to bars
    the guard would allow, so the model learns only the regime it will trade."""
    window_start: str = "09:25"
    window_end: str = "15:10"
    min_atr_pct: float = 0.0008     # ATR14 / close floor (doc 07)
    min_stop_pct: float = 0.0       # extra floor on SL distance as % of price (0 = off)
    max_range_atr: float = 4.0      # block if candle range > 4 x ATR


@dataclass
class CostConfig:
    """NSE equity intraday (MIS), 2026 schedule from doc 06. Verify against your broker."""
    brokerage_flat: float = 20.0
    brokerage_pct: float = 0.0003   # 0.03% -> per order charge = min(flat, pct * turnover)
    stt_sell_pct: float = 0.00025
    exchange_pct: float = 0.0000297
    sebi_pct: float = 0.000001
    stamp_buy_pct: float = 0.00003
    gst_pct: float = 0.18
    slippage_pct: float = 0.0003    # per side (doc 06 minimum: 0.03%)


@dataclass
class PortfolioConfig:
    """From the saved trading profile (11 Oct 2026)."""
    capital: float = 100_000.0
    risk_per_trade: float = 500.0
    daily_loss_limit: float = 1_000.0
    max_trades_per_day: int = 3
    max_concurrent: int = 2
    mis_leverage: float = 5.0       # notional cap = capital * leverage


@dataclass
class TrainConfig:
    n_splits: int = 5
    embargo_sessions: int = 1       # labels are session-bounded, so 1 session > 20-bar embargo
    holdout_frac: float = 0.2       # last 20% of sessions never touched until the final report
    calibration: str = "isotonic"   # or "sigmoid"
    min_trades_for_threshold: int = 150
    threshold_grid: tuple = tuple(round(x, 2) for x in [0.40 + 0.02 * i for i in range(21)])
    lgb_params: dict = field(default_factory=lambda: dict(
        objective="binary",
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=400,
        feature_fraction=0.8,
        bagging_fraction=0.7,
        bagging_freq=1,
        lambda_l2=5.0,
        verbose=-1,
        seed=42,
    ))
    num_boost_round: int = 600
    early_stopping_rounds: int = 50


@dataclass
class PipelineConfig:
    timeframe: str = "5m"           # "1m", "3m" or "5m"
    features: FeatureConfig = field(default_factory=FeatureConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    guard: GuardConfig = field(default_factory=GuardConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def tf_minutes(self) -> int:
        return int(self.timeframe.rstrip("m"))

    def to_dict(self) -> dict:
        return asdict(self)


def parse_hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def minutes_of_day(s: str) -> int:
    t = parse_hhmm(s)
    return t.hour * 60 + t.minute
