"""Phase 2: walk-forward LightGBM, OOF calibration, threshold choice, untouched holdout, artifact."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import backtest as bt
from .config import PipelineConfig
from .costs import cost_in_R
from .cv import holdout_split, walk_forward
from .features import build_features, feature_list
from .guard import static_guard_mask
from .labeling import triple_barrier

ARTIFACT_VERSION = 1


# ---------------------------------------------------------------- dataset
def prepare_dataset(stocks: pd.DataFrame, index_df: pd.DataFrame | None, cfg: PipelineConfig,
                    verbose: bool = True) -> tuple[pd.DataFrame, list[str]]:
    t0 = time.time()
    feats = build_features(stocks, index_df, cfg.features, cfg.tf_minutes, verbose)
    feats = feats.sort_values(["symbol", "ts"]).reset_index(drop=True)
    feats = triple_barrier(feats, cfg.labels)
    feats["tradeable"] = static_guard_mask(feats, cfg.guard, cfg.labels) & feats["y_valid"]
    cols = feature_list(cfg.features, with_index="idx_ret_since_open" in feats.columns)
    if verbose:
        tr = feats["tradeable"]
        print(f"dataset: {len(feats):,} bars, {tr.sum():,} tradeable, base rate y=1 "
              f"{feats.loc[tr, 'y'].mean():.3f}, {len(cols)} features  ({time.time() - t0:.0f}s)")
    return feats, cols


def friction_report(feats: pd.DataFrame, cfg: PipelineConfig) -> dict:
    """How much of 1R do costs eat at this timeframe / stop size? (computed before any model)."""
    d = feats.loc[feats["tradeable"]]
    if len(d) > 200_000:
        d = d.sample(200_000, random_state=0)
    P = cfg.portfolio
    f = cost_in_R(d["close"].to_numpy(), cfg.labels.sl_atr * d["atr"].to_numpy(), P.risk_per_trade,
                  cfg.costs, leverage_cap=P.capital * P.mis_leverage / max(P.max_concurrent, 1))
    f = f[np.isfinite(f)]
    q = np.percentile(f, [25, 50, 75]) if len(f) else [np.nan] * 3
    stop_pct = (cfg.labels.sl_atr * d["atr_pct"]).astype(float)
    med = float(q[1])
    rr = cfg.labels.tp_atr / cfg.labels.sl_atr
    return {
        "median_stop_pct": float(stop_pct.median() * 100),
        "friction_R_p25": float(q[0]), "friction_R_median": med, "friction_R_p75": float(q[2]),
        # win rate needed to break even if every trade ends at TP or SL
        "breakeven_win_rate_median": float((1 + med) / (1 + rr)),
        "base_rate_tp_first": float(d["y"].mean()),
    }


# ---------------------------------------------------------------- model
def _fit(X, y, Xes, yes, cfg: PipelineConfig, rounds: int | None = None):
    T = cfg.train
    dtr = lgb.Dataset(X, y, free_raw_data=True)
    if rounds is not None:
        return lgb.train(T.lgb_params, dtr, num_boost_round=rounds)
    des = lgb.Dataset(Xes, yes, reference=dtr)
    return lgb.train(T.lgb_params, dtr, num_boost_round=T.num_boost_round, valid_sets=[des],
                     callbacks=[lgb.early_stopping(T.early_stopping_rounds, verbose=False)])


def _es_split(sess_values: np.ndarray, train_sessions: np.ndarray, frac: float = 0.1):
    """Last 10% of the training sessions are used only for early stopping."""
    k = max(1, int(len(train_sessions) * frac))
    es = train_sessions[-k:]
    fit = train_sessions[:-k - 1] if len(train_sessions) > k + 1 else train_sessions[:-k]
    return np.isin(sess_values, fit), np.isin(sess_values, es)


class Calibrator:
    def __init__(self, method: str):
        self.method = method
        self.model = None

    def fit(self, raw: np.ndarray, y: np.ndarray):
        if self.method == "isotonic":
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw, y)
        else:
            self.model = LogisticRegression(C=1e6).fit(_logit(raw)[:, None], y)
        return self

    def predict(self, raw: np.ndarray) -> np.ndarray:
        if self.method == "isotonic":
            return self.model.predict(raw)
        return self.model.predict_proba(_logit(raw)[:, None])[:, 1]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_table(prob: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"p": prob, "y": y})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    return df.groupby("bin").agg(pred=("p", "mean"), actual=("y", "mean"), n=("y", "size")).round(3)


# ---------------------------------------------------------------- threshold
def threshold_table(feats: pd.DataFrame, prob: np.ndarray, cfg: PipelineConfig) -> pd.DataFrame:
    grid = cfg.train.threshold_grid
    sig = feats["tradeable"].to_numpy() & (prob >= min(grid))
    all_tr = bt.simulate_trades(feats, sig, cfg, prob)
    if all_tr.empty:
        return pd.DataFrame()
    all_tr = bt.size_and_cost(all_tr, cfg)
    rows = []
    for thr in grid:
        sel = bt.select_trades(all_tr[all_tr["prob"] >= thr], cfg, portfolio=False)
        m = bt.metrics(sel, cfg)
        rows.append({"threshold": thr, **{k: m.get(k) for k in
                     ("trades", "win_rate", "profit_factor", "expectancy_R", "avg_friction_R", "net_pnl_rs")}})
    return pd.DataFrame(rows)


def choose_threshold(tbl: pd.DataFrame, min_trades: int) -> float:
    ok = tbl[(tbl["trades"].fillna(0) >= min_trades)]
    if ok.empty:
        return float(tbl["threshold"].min())
    return float(ok.sort_values(["expectancy_R", "threshold"], ascending=[False, True]).iloc[0]["threshold"])


# ---------------------------------------------------------------- main entry
def run(stocks: pd.DataFrame, index_df: pd.DataFrame | None, cfg: PipelineConfig,
        out_dir: str | Path = "artifacts", verbose: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)

    feats, cols = prepare_dataset(stocks, index_df, cfg, verbose)
    fr = friction_report(feats, cfg)
    log(f"friction: median stop {fr['median_stop_pct']:.2f}% of price, costs = "
        f"{fr['friction_R_median']:.2f}R per trade -> need ~{fr['breakeven_win_rate_median']:.0%} wins "
        f"(base rate {fr['base_rate_tp_first']:.0%})")

    data = feats[feats["tradeable"]].reset_index(drop=True)
    X = data[cols].to_numpy(np.float32)
    y = data["y"].to_numpy(np.int8)
    sess = data["session"].to_numpy()
    dev_s, hold_s = holdout_split(data["session"], cfg.train.holdout_frac)
    log(f"sessions: dev {len(dev_s)} ({pd.Timestamp(dev_s[0]):%Y-%m-%d}..{pd.Timestamp(dev_s[-1]):%Y-%m-%d}), "
        f"holdout {len(hold_s)} ({pd.Timestamp(hold_s[0]):%Y-%m-%d}..{pd.Timestamp(hold_s[-1]):%Y-%m-%d})")

    # ---- walk-forward: each fold model is calibrated on its own validation block, so a
    # probability means the same thing in every fold; the last fold's model + calibrator
    # become the shipped artifact (no score-distribution mismatch between model and calibrator).
    oof_raw = np.full(len(data), np.nan)
    oof_prob = np.full(len(data), np.nan)
    fold_rows, models, calibs = [], [], []
    for i, (tr_s, va_s) in enumerate(walk_forward(dev_s, cfg.train.n_splits, cfg.train.embargo_sessions)):
        fit_m, es_m = _es_split(sess, tr_s)
        va_m = np.isin(sess, va_s)
        model = _fit(X[fit_m], y[fit_m], X[es_m], y[es_m], cfg)
        raw = model.predict(X[va_m], num_iteration=model.best_iteration)
        cal = Calibrator(cfg.train.calibration).fit(raw, y[va_m])
        oof_raw[va_m], oof_prob[va_m] = raw, cal.predict(raw)
        models.append(model)
        calibs.append(cal)
        auc = roc_auc_score(y[va_m], raw) if len(np.unique(y[va_m])) > 1 else np.nan
        fold_rows.append({"fold": i + 1, "train_sessions": len(tr_s), "val_sessions": len(va_s),
                          "val_from": str(pd.Timestamp(va_s[0]).date()), "val_to": str(pd.Timestamp(va_s[-1]).date()),
                          "best_iter": model.best_iteration, "auc": round(float(auc), 4),
                          "base_rate": round(float(y[va_m].mean()), 4)})
        log(f"  fold {i + 1}: train {len(tr_s)} sess, val {va_s[0]!s:.10}..{va_s[-1]!s:.10}  "
            f"AUC {auc:.4f}  iters {model.best_iteration}")
    oof_m = ~np.isnan(oof_raw)

    # ---- threshold chosen on validation blocks only (backtest with costs, one position per symbol)
    oof_sessions = np.unique(sess[oof_m])
    full_oof = feats[feats["session"].isin(oof_sessions)].reset_index(drop=True)
    p_full = _map_prob(full_oof, data, oof_prob)
    thr_tbl = threshold_table(full_oof, p_full, cfg)
    thr = choose_threshold(thr_tbl, cfg.train.min_trades_for_threshold)
    row = thr_tbl.loc[thr_tbl["threshold"] == thr]
    oof_edge = bool(len(row) and (row["expectancy_R"].fillna(-1).iloc[0] > 0)
                    and row["trades"].iloc[0] >= cfg.train.min_trades_for_threshold)
    log(f"chosen threshold (validation blocks): {thr:.2f}  "
        f"{'positive' if oof_edge else 'NO positive'} post-cost expectancy found")
    per_fold = _per_fold_backtest(full_oof, p_full, thr, fold_rows, cfg)

    final, calib = models[-1], calibs[-1]

    # ---- holdout: touched once
    ho_m = np.isin(sess, hold_s)
    ho_prob_rows = calib.predict(final.predict(X[ho_m], num_iteration=final.best_iteration))
    full_ho = feats[feats["session"].isin(hold_s)].reset_index(drop=True)
    ho_rows = data[ho_m].reset_index(drop=True)
    p_ho = _map_prob(full_ho, ho_rows, ho_prob_rows)
    ho_auc = roc_auc_score(y[ho_m], ho_prob_rows) if len(np.unique(y[ho_m])) > 1 else np.nan
    sig = full_ho["tradeable"].to_numpy() & (p_ho >= thr)
    tr_sig, m_sig = bt.run_backtest(full_ho, sig, p_ho, cfg, portfolio=False)
    tr_pf, m_pf = bt.run_backtest(full_ho, sig, p_ho, cfg, portfolio=True)
    stress = _with_slippage(cfg, 1.5)
    _, m_stress = bt.run_backtest(full_ho, sig, p_ho, stress, portfolio=False)
    base_sig = full_ho["tradeable"].to_numpy()
    _, m_base = bt.run_backtest(full_ho, base_sig, np.zeros(len(full_ho)), cfg, portfolio=False)

    ho_thr_tbl = threshold_table(full_ho, p_ho, cfg)   # for information only; NOT used for selection

    imp = pd.Series(final.feature_importance("gain"), index=cols).sort_values(ascending=False)
    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "timeframe": cfg.timeframe,
        "symbols": int(data["symbol"].nunique()),
        "rows_tradeable": int(len(data)),
        "friction": fr,
        "folds": fold_rows,
        "oof_auc": float(roc_auc_score(y[oof_m], oof_raw[oof_m])),
        "threshold": thr,
        "validation_edge_found": oof_edge,
        "final_model": f"fold {len(models)} model ({final.best_iteration} trees), calibrated on its own validation block",
        "holdout": {
            "from": str(pd.Timestamp(hold_s[0]).date()), "to": str(pd.Timestamp(hold_s[-1]).date()),
            "auc": float(ho_auc), "base_rate": float(y[ho_m].mean()),
            "signal_quality": m_sig, "portfolio": m_pf, "stress_1.5x_slippage": m_stress,
            "no_model_baseline": m_base,
            "gates_signal_quality": bt.gate_check(m_sig),
            "gates_portfolio": bt.gate_check(m_pf),
        },
    }
    tables = {
        "threshold_oof": thr_tbl, "per_fold_at_threshold": per_fold, "threshold_holdout_info_only": ho_thr_tbl,
        "calibration_oof": calibration_table(oof_prob[oof_m], y[oof_m]),
        "calibration_holdout": calibration_table(ho_prob_rows, y[ho_m]),
        "holdout_by_hour": bt.breakdown(tr_sig, "hour"),
        "holdout_by_month": bt.breakdown(tr_sig, "month"),
        "holdout_portfolio_by_month": bt.breakdown(tr_pf, "month"),
        "feature_importance": imp.round(1).to_frame("gain"),
    }

    # ---- artifact (everything the live server needs to reproduce scores)
    version = datetime.now().strftime("%Y%m%d-%H%M%S")
    artifact = {
        "artifact_version": ARTIFACT_VERSION,
        "model_version": version,
        "booster": final.model_to_string(),
        "calibrator": calib,
        "features": cols,
        "threshold": thr,
        "config": cfg.to_dict(),
        "train_range": [str(pd.Timestamp(dev_s[0]).date()), f"before {fold_rows[-1]['val_from']}"],
        "calibration_range": [fold_rows[-1]["val_from"], fold_rows[-1]["val_to"]],
        "holdout_range": [report["holdout"]["from"], report["holdout"]["to"]],
        "report": report,
    }
    path = out_dir / f"model_{cfg.timeframe}_{version}.joblib"
    joblib.dump(artifact, path)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    tdir = out_dir / "tables"
    tdir.mkdir(exist_ok=True)
    for k, v in tables.items():
        v.to_csv(tdir / f"{k}.csv")
    tr_sig.to_csv(out_dir / "holdout_trades_signal_quality.csv", index=False)
    tr_pf.to_csv(out_dir / "holdout_trades_portfolio.csv", index=False)
    report["artifact_path"] = str(path)
    log(f"saved {path}")
    return {"report": report, "tables": tables, "trades": tr_sig, "trades_portfolio": tr_pf,
            "artifact_path": str(path)}


def _per_fold_backtest(full: pd.DataFrame, p: np.ndarray, thr: float, folds: list, cfg) -> pd.DataFrame:
    """Post-cost result at the chosen threshold inside each validation block (stability check)."""
    rows = []
    day = full["session"].dt.strftime("%Y-%m-%d")
    for f in folds:
        m = ((day >= f["val_from"]) & (day <= f["val_to"])).to_numpy()
        sub = full[m].reset_index(drop=True)
        _, met = bt.run_backtest(sub, sub["tradeable"].to_numpy() & (p[m] >= thr), p[m], cfg, portfolio=False)
        rows.append({"fold": f["fold"], "from": f["val_from"], "to": f["val_to"], "auc": f["auc"],
                     **{k: met.get(k) for k in ("trades", "win_rate", "profit_factor", "expectancy_R")}})
    return pd.DataFrame(rows)


def _map_prob(full: pd.DataFrame, rows: pd.DataFrame, p_rows: np.ndarray) -> np.ndarray:
    """Spread row-level probabilities back onto the full bar frame (0 where not scored)."""
    key_full = pd.MultiIndex.from_arrays([full["symbol"], full["ts"]])
    s = pd.Series(p_rows, index=pd.MultiIndex.from_arrays([rows["symbol"], rows["ts"]]))
    return s.reindex(key_full).fillna(0.0).to_numpy()


def _with_slippage(cfg: PipelineConfig, mult: float) -> PipelineConfig:
    import copy
    c = copy.deepcopy(cfg)
    c.costs.slippage_pct *= mult
    return c


def load_artifact(path: str | Path) -> dict:
    art = joblib.load(path)
    art["model"] = lgb.Booster(model_str=art["booster"])
    return art


def predict_proba(art: dict, feats: pd.DataFrame) -> np.ndarray:
    raw = art["model"].predict(feats[art["features"]].to_numpy(np.float32))
    return art["calibrator"].predict(raw)
