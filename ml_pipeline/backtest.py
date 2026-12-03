"""Cost-aware, non-overlapping backtester (doc 06) with portfolio rules from the trading profile.

Fill model (conservative):
  * signal at close of bar t  -> buy at OPEN of bar t+1 plus slippage
  * stop / target measured from that open with ATR of bar t
  * a bar touching both stop and target -> stop
  * gap through the stop fills at the bar open; all exits pay slippage
  * forced exit at the close of the last bar ending <= 15:15 IST, or after H bars
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import PipelineConfig, minutes_of_day
from .costs import charges


def _future(arr: np.ndarray, k: int) -> np.ndarray:
    out = np.full(arr.shape, np.nan)
    if k < len(arr):
        out[:-k] = arr[k:]
    return out


def simulate_trades(feats: pd.DataFrame, signal: np.ndarray, cfg: PipelineConfig,
                    prob: np.ndarray | None = None) -> pd.DataFrame:
    """Outcome of every candidate signal on its own (no portfolio interaction yet).

    `feats` sorted by (symbol, ts); `signal` boolean array aligned to it.
    """
    L, C = cfg.labels, cfg.costs
    sq = minutes_of_day(L.square_off)
    tf = cfg.tf_minutes
    sym = pd.factorize(feats["symbol"])[0].astype(float)
    ses = pd.factorize(feats["session"])[0].astype(float)
    o = feats["open"].to_numpy(float)
    h = feats["high"].to_numpy(float)
    lo = feats["low"].to_numpy(float)
    c = feats["close"].to_numpy(float)
    atr = feats["atr"].to_numpy(float)
    cmin = feats["close_min"].to_numpy(float)
    n = len(feats)

    same = lambda k: (_future(sym, k) == sym) & (_future(ses, k) == ses) & (_future(cmin, k) <= sq)  # noqa: E731
    entry_ok = same(1)
    cand = np.asarray(signal, bool) & entry_ok & np.isfinite(atr) & (atr > 0)
    idx = np.flatnonzero(cand)
    if len(idx) == 0:
        return pd.DataFrame()

    entry_raw = _future(o, 1)[idx]
    sl = entry_raw - L.sl_atr * atr[idx]
    tp = entry_raw + L.tp_atr * atr[idx]
    exit_px = np.full(len(idx), np.nan)
    exit_type = np.zeros(len(idx), dtype=np.int8)
    exit_k = np.zeros(len(idx), dtype=np.int16)
    done = np.zeros(len(idx), dtype=bool)

    for k in range(1, L.max_hold_bars + 1):
        valid = same(k)[idx] & ~done
        fo, fh, fl, fc = (_future(a, k)[idx] for a in (o, h, lo, c))
        hit_sl = valid & (fl <= sl)
        hit_tp = valid & (fh >= tp) & ~hit_sl
        exit_px[hit_sl] = np.minimum(sl, fo)[hit_sl]
        exit_px[hit_tp] = np.maximum(tp, fo)[hit_tp] if k > 1 else tp[hit_tp]
        exit_type[hit_sl], exit_type[hit_tp] = -1, 1
        exit_k[hit_sl | hit_tp] = k
        done |= hit_sl | hit_tp
        still = valid & ~done
        exit_px[still] = fc[still]            # provisional time exit at this bar's close
        exit_k[still] = k

    ts = feats["ts"].to_numpy()
    step = np.timedelta64(tf, "m")
    entry_fill = entry_raw * (1 + C.slippage_pct)
    exit_fill = exit_px * (1 - C.slippage_pct)
    out = pd.DataFrame({
        "symbol": feats["symbol"].to_numpy()[idx],
        "signal_ts": ts[idx],
        "entry_ts": ts[idx + 1],
        "exit_ts": ts[np.minimum(idx + exit_k, n - 1)] + step,
        "entry_fill": entry_fill,
        "stop": sl,
        "target": tp,
        "exit_fill": exit_fill,
        "exit_type": exit_type,
        "bars_held": exit_k,
        "prob": prob[idx] if prob is not None else np.nan,
    })
    return out.dropna(subset=["exit_fill"]).reset_index(drop=True)


def size_and_cost(tr: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    P, C = cfg.portfolio, cfg.costs
    tr = tr.copy()
    risk_ps = tr["entry_fill"] - tr["stop"]
    qty = np.floor(P.risk_per_trade / risk_ps)
    notional_cap = P.capital * P.mis_leverage / max(P.max_concurrent, 1)
    qty = np.minimum(qty, np.floor(notional_cap / tr["entry_fill"]))
    tr["qty"] = qty
    tr = tr[tr["qty"] >= 1].copy()
    buy_v = tr["qty"] * tr["entry_fill"]
    sell_v = tr["qty"] * tr["exit_fill"]
    tr["charges"] = charges(buy_v, sell_v, C)
    tr["gross_pnl"] = tr["qty"] * (tr["exit_fill"] - tr["entry_fill"])
    tr["net_pnl"] = tr["gross_pnl"] - tr["charges"]
    tr["risk_rs"] = tr["qty"] * (tr["entry_fill"] - tr["stop"])
    tr["R"] = tr["net_pnl"] / tr["risk_rs"]
    # friction in R: charges + both slippage legs, relative to planned risk
    slip_rs = tr["qty"] * (tr["entry_fill"] / (1 + C.slippage_pct) * C.slippage_pct
                           + tr["exit_fill"] / (1 - C.slippage_pct) * C.slippage_pct)
    tr["friction_R"] = (tr["charges"] + slip_rs) / tr["risk_rs"]
    return tr.reset_index(drop=True)


def select_trades(tr: pd.DataFrame, cfg: PipelineConfig, portfolio: bool) -> pd.DataFrame:
    """Apply sequential rules. portfolio=False -> only one position per symbol at a time
    (measures raw signal quality). portfolio=True -> also max concurrent, max trades/day,
    daily loss kill-switch, highest-probability signal first when several fire together."""
    if tr.empty:
        return tr
    P = cfg.portfolio
    tr = tr.sort_values(["entry_ts", "prob"], ascending=[True, False]).reset_index(drop=True)
    entry = tr["entry_ts"].to_numpy()
    exit_ = tr["exit_ts"].to_numpy()
    syms = tr["symbol"].to_numpy()
    pnl = tr["net_pnl"].to_numpy()
    day = tr["entry_ts"].dt.normalize().to_numpy()
    busy: dict[str, np.datetime64] = {}
    keep = np.zeros(len(tr), bool)
    cur_day, day_taken = None, []
    for i in range(len(tr)):
        if busy.get(syms[i], entry[i]) > entry[i]:
            continue
        if portfolio:
            if day[i] != cur_day:
                cur_day, day_taken = day[i], []
            if len(day_taken) >= P.max_trades_per_day:
                continue
            if sum(1 for j in day_taken if exit_[j] > entry[i]) >= P.max_concurrent:
                continue
            realized = sum(pnl[j] for j in day_taken if exit_[j] <= entry[i])
            if realized <= -P.daily_loss_limit:
                continue
            day_taken.append(i)
        busy[syms[i]] = exit_[i]
        keep[i] = True
    return tr[keep].reset_index(drop=True)


@dataclass
class Gates:
    profit_factor: float = 1.35
    win_rate: float = 0.48
    max_dd_pct: float = 10.0


def metrics(tr: pd.DataFrame, cfg: PipelineConfig) -> dict:
    if tr is None or tr.empty:
        return {"trades": 0}
    pos, neg = tr.loc[tr.net_pnl > 0, "net_pnl"].sum(), -tr.loc[tr.net_pnl < 0, "net_pnl"].sum()
    gpos, gneg = tr.loc[tr.gross_pnl > 0, "gross_pnl"].sum(), -tr.loc[tr.gross_pnl < 0, "gross_pnl"].sum()
    eq = cfg.portfolio.capital + tr.sort_values("exit_ts")["net_pnl"].cumsum()
    peak = np.maximum.accumulate(np.r_[cfg.portfolio.capital, eq.to_numpy()])[1:]
    dd = ((peak - eq) / peak).max() * 100
    sessions = tr["entry_ts"].dt.normalize().nunique()
    return {
        "trades": int(len(tr)),
        "sessions_traded": int(sessions),
        "win_rate": float((tr.net_pnl > 0).mean()),
        "tp_rate": float((tr.exit_type == 1).mean()),
        "sl_rate": float((tr.exit_type == -1).mean()),
        "profit_factor": float(pos / neg) if neg > 0 else float("inf"),
        "gross_profit_factor": float(gpos / gneg) if gneg > 0 else float("inf"),
        "expectancy_R": float(tr["R"].mean()),
        "avg_friction_R": float(tr["friction_R"].mean()),
        "net_pnl_rs": float(tr["net_pnl"].sum()),
        "charges_rs": float(tr["charges"].sum()),
        "max_dd_pct": float(dd),
    }


def hour_bucket(ts: pd.Series) -> pd.Series:
    m = ts.dt.hour * 60 + ts.dt.minute
    return pd.cut(m, [0, 11 * 60, 13 * 60 + 30, 24 * 60], right=False,
                  labels=["09:25-11:00", "11:00-13:30", "13:30-15:10"])


def breakdown(tr: pd.DataFrame, by: str) -> pd.DataFrame:
    if tr.empty:
        return pd.DataFrame()
    key = {"month": tr["entry_ts"].dt.to_period("M").astype(str),
           "hour": hour_bucket(tr["entry_ts"]),
           "symbol": tr["symbol"]}[by]
    g = tr.groupby(key, observed=True)
    return pd.DataFrame({
        "trades": g.size(),
        "win_rate": g.apply(lambda d: (d.net_pnl > 0).mean(), include_groups=False),
        "expectancy_R": g["R"].mean(),
        "net_pnl_rs": g["net_pnl"].sum(),
        "profit_factor": g.apply(lambda d: d.loc[d.net_pnl > 0, "net_pnl"].sum()
                                 / max(-d.loc[d.net_pnl < 0, "net_pnl"].sum(), 1e-9), include_groups=False),
    }).round(3)


def gate_check(m: dict, gates: Gates = Gates()) -> dict:
    if not m.get("trades"):
        return {"passed": False, "reason": "no trades"}
    checks = {
        f"profit_factor >= {gates.profit_factor}": m["profit_factor"] >= gates.profit_factor,
        f"win_rate >= {gates.win_rate:.0%}": m["win_rate"] >= gates.win_rate,
    }
    if m.get("max_dd_pct") is not None:
        checks[f"max_drawdown < {gates.max_dd_pct}%"] = m["max_dd_pct"] < gates.max_dd_pct
    return {"passed": all(checks.values()), **checks}


def run_backtest(feats: pd.DataFrame, signal: np.ndarray, prob: np.ndarray, cfg: PipelineConfig,
                 portfolio: bool) -> tuple[pd.DataFrame, dict]:
    tr = simulate_trades(feats, signal, cfg, prob)
    if tr.empty:
        return tr, {"trades": 0}
    tr = select_trades(size_and_cost(tr, cfg), cfg, portfolio)
    m = metrics(tr, cfg)
    if not portfolio and m.get("trades"):
        m["max_dd_pct"] = None   # every signal on every symbol at once: drawdown % is not meaningful
    return tr, m
