"""Builds kaggle/scalp_bot_train.ipynb: one self-contained notebook that writes the
ml_pipeline package + tests into /kaggle/working and runs the full Phase 1-2 pipeline.

Run from the repo root:  python scripts/build_kaggle_notebook.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Scalping bot — Phase 1–2 training (long-only, NSE intraday)

Builds the causal features, triple-barrier labels, purged walk-forward LightGBM, per-fold calibration,
and the 2026 NSE cost-aware backtester from the documentation pack, then tests the model once on an
untouched holdout and checks the doc-06 promotion gates.

**Before running**
1. *Add Input* → attach a dataset of **1-minute or 5-minute OHLCV** CSV/parquet files for NSE stocks
   (one file per symbol, or a long file with a `symbol`/`ticker` column). Your own `nse_data.zip`
   uploaded as a private dataset works too.
2. Optional but recommended: also attach a **NIFTY 50 index** minute file — it adds market-direction
   features (your 12 Oct backtest found trading with Nifty's direction helped most).
3. CPU session is enough (LightGBM on CPU). Internet is not needed.
4. Edit the settings cell, then *Run All*. With no data attached it runs a synthetic dry run.

Outputs land in `/kaggle/working/artifacts/` — the `.joblib` model is what the local inference server (Phase 3) will load."""))

cells.append(md("## 1 · Write the pipeline package"))
for sub in ("ml_pipeline", "tests"):
    for f in sorted((ROOT / sub).glob("*.py")):
        cells.append(code(f"%%writefile {sub}/{f.name}\n" + f.read_text()))
cells.insert(2, code("import os\nos.chdir('/kaggle/working') if os.path.isdir('/kaggle/working') else None\n"
                     "os.makedirs('ml_pipeline', exist_ok=True); os.makedirs('tests', exist_ok=True)\n"
                     "open('pytest.ini','w').write('[pytest]\\npythonpath = .\\ntestpaths = tests\\n')\n"
                     "print(os.getcwd())"))

cells.append(md("## 2 · Unit tests (doc 08 Stage 1 leakage audit, live-buffer parity, labels, costs, CV)\n"
                "Training stops here if any test fails."))
cells.append(code("""import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-2000:])
assert r.returncode == 0, "tests failed - fix before training\""""))

cells.append(md("## 3 · Settings"))
cells.append(code("""DATA_DIR      = "/kaggle/input"   # searched recursively for .csv / .parquet
TIMEFRAME     = "5m"              # "5m" recommended; "3m"/"1m" only if the friction check below says costs < ~0.35R
START, END    = "2022-01-01", None  # limit history to keep memory sane on 1-minute data
SYMBOLS       = None              # e.g. ["RELIANCE", "HDFCBANK"]; None = everything found
MAX_SYMBOLS   = 80                # keep the most liquid N by median daily turnover
INDEX_SYMBOL  = None              # e.g. "NIFTY 50"; None = auto-detect a NIFTY 50 file

from ml_pipeline.config import PipelineConfig
cfg = PipelineConfig(timeframe=TIMEFRAME)
# Everything below is the doc defaults + your trading profile; change here, not in the package.
cfg.labels.tp_atr, cfg.labels.sl_atr, cfg.labels.max_hold_bars = 1.5, 1.0, 15
cfg.guard.min_stop_pct = 0.0          # e.g. 0.004 = only trade when the stop is >= 0.4% of price
cfg.costs.slippage_pct = 0.0003       # per side
cfg.portfolio.capital, cfg.portfolio.risk_per_trade = 100_000, 500
cfg.portfolio.daily_loss_limit, cfg.portfolio.max_trades_per_day, cfg.portfolio.max_concurrent = 1_000, 3, 2
cfg.train.min_trades_for_threshold = 150"""))

cells.append(md("## 4 · Load data"))
cells.append(code("""import warnings, glob, os
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from ml_pipeline.data_loader import load_directory, top_liquid, resample

has_data = os.path.isdir(DATA_DIR) and any(
    p.endswith((".csv", ".parquet")) for p in glob.glob(f"{DATA_DIR}/**/*", recursive=True))
if has_data:
    stocks, index_df = load_directory(DATA_DIR, cfg.tf_minutes, symbols=SYMBOLS,
                                      index_symbol=INDEX_SYMBOL, start=START, end=END)
    if MAX_SYMBOLS:
        stocks = top_liquid(stocks, MAX_SYMBOLS)
    DRY_RUN = False
else:
    print("No data attached -> synthetic DRY RUN (results mean nothing; this only proves the pipeline runs).")
    from ml_pipeline.synthetic import make_bars
    s1, i1 = make_bars(n_symbols=10, n_sessions=120)
    stocks, index_df = resample(s1, cfg.tf_minutes), resample(i1, cfg.tf_minutes)
    cfg.train.min_trades_for_threshold = 50
    DRY_RUN = True
print(stocks.groupby("symbol").size().describe().round(0).to_string())"""))

cells.append(md("""## 5 · Friction check — can this timeframe pay for itself?
Before any model: with a 1×ATR stop and ₹500 risk, how much of 1R do charges + slippage eat, and what win rate
would a 1.5 : 1 trade need just to break even? If the needed win rate is far above the base rate, no model will fix it —
move to a higher timeframe or raise `cfg.guard.min_stop_pct`."""))
cells.append(code("""from ml_pipeline.train import prepare_dataset, friction_report
import copy
rows = []
sub0 = stocks[stocks.symbol.isin(stocks["symbol"].drop_duplicates().head(15))]
for tf in (1, 3, 5, 15):
    if tf < cfg.tf_minutes or tf % cfg.tf_minutes:   # can only aggregate upward from the loaded bars
        continue
    c2 = copy.deepcopy(cfg); c2.timeframe = f"{tf}m"
    f, _ = prepare_dataset(resample(sub0, tf) if tf > cfg.tf_minutes else sub0, None, c2, verbose=False)
    rows.append({"timeframe": f"{tf}m", **friction_report(f, c2)})
friction = pd.DataFrame(rows).set_index("timeframe")
print("Set TIMEFRAME = '1m' in settings to also see the 1m / 3m rows." if cfg.tf_minutes > 1 else "")
friction.round(3)"""))

cells.append(md("## 6 · Train: walk-forward → calibrate → choose threshold → one holdout test"))
cells.append(code("""from ml_pipeline import train
res = train.run(stocks, index_df, cfg, out_dir="artifacts")
rep, tbl = res["report"], res["tables"]"""))

cells.append(md("## 7 · Results"))
cells.append(code("""def show(m): return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}
print("DRY RUN - synthetic data\\n" if DRY_RUN else "", end="")
print("validation blocks found a positive post-cost edge:", rep["validation_edge_found"], "| threshold", rep["threshold"])
print("holdout", rep["holdout"]["from"], "->", rep["holdout"]["to"], "| AUC", round(rep["holdout"]["auc"], 4),
      "| base rate", round(rep["holdout"]["base_rate"], 3))
summary = pd.DataFrame({k: show(rep["holdout"][k]) for k in
    ("signal_quality", "portfolio", "stress_1.5x_slippage", "no_model_baseline")})
display(pd.DataFrame(rep["folds"]))
display(tbl["per_fold_at_threshold"])
display(summary)
print("Promotion gates (portfolio):", rep["holdout"]["gates_portfolio"])"""))
cells.append(code("""display(tbl["threshold_oof"].round(3))
display(tbl["calibration_holdout"])
display(tbl["holdout_by_hour"]); display(tbl["holdout_by_month"])
display(tbl["feature_importance"].head(15))"""))
cells.append(code("""import matplotlib.pyplot as plt, matplotlib.dates as mdates
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
tp = res["trades_portfolio"].sort_values("exit_ts")
if len(tp):
    ax[0].plot(tp["exit_ts"], cfg.portfolio.capital + tp["net_pnl"].cumsum(), lw=2, color="#2a6fdb",
               drawstyle="steps-post")
    loc = mdates.AutoDateLocator(maxticks=7)
    ax[0].xaxis.set_major_locator(loc); ax[0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
ax[0].axhline(cfg.portfolio.capital, color="#999", lw=1, ls="--")
ax[0].set_title("Holdout equity, portfolio rules, after costs (₹)", loc="left")
cal = tbl["calibration_holdout"]
ax[1].plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
ax[1].plot(cal["pred"], cal["actual"], marker="o", ms=8, lw=2, color="#2a6fdb")
lo, hi = min(cal["pred"].min(), cal["actual"].min()) - .03, max(cal["pred"].max(), cal["actual"].max()) + .03
ax[1].set_xlim(lo, hi); ax[1].set_ylim(lo, hi)
ax[1].set_xlabel("predicted P(target before stop)"); ax[1].set_ylabel("actual hit rate")
ax[1].set_title("Holdout calibration (deciles; dashed = perfect)", loc="left")
for a in ax:
    a.grid(alpha=.25); a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()"""))

cells.append(md("## 8 · Package outputs"))
cells.append(code("""import shutil, json
friction.to_csv("artifacts/tables/friction_by_timeframe.csv")
shutil.make_archive("scalp_bot_artifacts", "zip", "artifacts")
print("model:", res["artifact_path"])
print("download /kaggle/working/scalp_bot_artifacts.zip from the Output tab")"""))

cells.append(md("""### Reading the result
* **Promote only if** the *portfolio* row passes all doc-06 gates (PF ≥ 1.35, win rate ≥ 48%, max DD < 10%),
  the 1.5× slippage stress row is still positive, the per-fold table is positive in most folds (not one lucky block),
  and no single month or hour bucket carries the whole result.
* If the validation blocks found **no** positive edge, the holdout numbers are informational only — change the hypothesis
  (timeframe, barrier sizes, `min_stop_pct`, features), don't tune the threshold on the holdout.
* Next phase: the local FastAPI server loads `model_*.joblib` and rebuilds features with `ml_pipeline.features`
  on a buffer of ≥ 11 sessions (parity is already unit-tested)."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
out = ROOT / "kaggle" / "scalp_bot_train.ipynb"
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
