"""NSE equity intraday round-trip charges (doc 06, 2026 schedule)."""
from __future__ import annotations

import numpy as np

from .config import CostConfig


def charges(buy_value, sell_value, c: CostConfig):
    """Statutory + broker charges in rupees for one round trip (vectorised).

    Slippage is NOT included here; it is applied to fill prices.
    """
    buy_value = np.asarray(buy_value, dtype=float)
    sell_value = np.asarray(sell_value, dtype=float)
    brokerage = np.minimum(c.brokerage_flat, c.brokerage_pct * buy_value) + \
        np.minimum(c.brokerage_flat, c.brokerage_pct * sell_value)
    turnover = buy_value + sell_value
    stt = c.stt_sell_pct * sell_value
    exch = c.exchange_pct * turnover
    sebi = c.sebi_pct * turnover
    stamp = c.stamp_buy_pct * buy_value
    gst = c.gst_pct * (brokerage + exch + sebi)
    return brokerage + stt + exch + sebi + stamp + gst


def cost_in_R(price, stop_dist, risk_rupees: float, c: CostConfig, leverage_cap: float | None = None):
    """Expected round-trip friction (charges + 2x slippage) as a fraction of the planned risk.

    Useful to see *before training* whether a timeframe/stop size can ever pay for itself.
    """
    price = np.asarray(price, dtype=float)
    stop_dist = np.asarray(stop_dist, dtype=float)
    qty = np.floor(risk_rupees / stop_dist)
    if leverage_cap is not None:
        qty = np.minimum(qty, np.floor(leverage_cap / price))
    qty = np.where(qty >= 1, qty, np.nan)
    value = qty * price
    friction = charges(value, value, c) + 2 * c.slippage_pct * value
    return friction / (qty * stop_dist)
