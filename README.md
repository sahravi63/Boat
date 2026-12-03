# scalp-bot — long-only NSE intraday signal model

Phases 1–2 of `docs/09_AI_AGENT_WORKFLOW_PROMPTS.md` are built: causal features, triple-barrier labels, purged walk-forward LightGBM, calibration, and a 2026 NSE cost-aware backtester. Phases 3–6 (local server, OCR, extension, paper-trading log) come next. `backend/` and `extension/` are still empty.

## Train on Kaggle
1. Kaggle → *New Notebook* → *File → Import Notebook* → `kaggle/scalp_bot_train.ipynb`.
2. *Add Input*: a dataset of 1-min or 5-min NSE stock OHLCV files, plus a NIFTY 50 index minute file if you have one.
3. Edit the **Settings** cell, then *Run All*. The notebook writes the package, runs the unit tests (it stops if any fail), checks friction, trains and reports.
4. Download `scalp_bot_artifacts.zip` from the Output tab.

If you change code in `ml_pipeline/`, rebuild the notebook with `python scripts/build_kaggle_notebook.py`.

## Run locally
```
pip install -r requirements.txt
python -m pytest -q
```

## Pipeline design (and where it departs from the docs)
| Step | What it does |
|---|---|
| Bars | Each bar is labelled by its start time, in IST. Only regular-session bars are kept. 1-min data is aggregated to `TIMEFRAME`, aligned to 09:15. |
| Features | The 16 features from doc 05, 4 extras (volume vs. the same time of day, position in today's range, gap in ATRs, move since the open in ATRs), and 4 Nifty-context features when an index file is supplied. ATR uses the intraday true range, so overnight gaps don't inflate stops. |
| Labels | +1.5 ATR target and −1.0 ATR stop, both measured from the close of the signal bar, with a 15-bar limit. A bar that touches both counts as a stop. Labels never cross a session and never run past 15:15. |
| Training rows | Only bars the Risk Guard would allow: closing between 09:25 and 15:10, ATR/price ≥ 0.08%, candle range ≤ 4 ATR, and at least 60 bars of warm-up. |
| CV | Expanding walk-forward over whole sessions (5 folds) with a 1-session embargo, which is ≥ 75 bars and so more than the 20-bar minimum. Early stopping uses the tail of each training window, never the validation block. |
| Calibration | Each fold model gets an isotonic calibration on its own validation block. The shipped model is the last fold's model with its own calibrator. That way the model and calibrator always match: re-fitting on all data shifted the score distribution and broke the threshold. |
| Threshold | Chosen on the validation blocks with the full cost backtest. The report flags the case where no threshold has a positive post-cost expectancy. |
| Holdout | The last 20% of sessions, scored once. Results are reported four ways: every signal (one position per symbol), portfolio rules, 1.5× slippage stress, and a no-model baseline. |
| Backtest fills | Entry at the next bar's open plus slippage. Every exit also pays slippage. A gap through the stop fills at the open. Charges: brokerage min(₹20, 0.03%), STT 0.025% on the sell side, exchange 0.00297%, SEBI fee, stamp duty 0.003% on the buy side, and 18% GST. |
| Portfolio rules | Your trading profile: ₹1,00,000 capital, ₹500 risk per trade, ₹1,000 daily loss stop, 3 trades a day, 2 open at once, 5× MIS notional cap. |

## Tests (17)
- The doc 08 Stage 1 future-mutation leakage audit on 1-min and 5-min bars.
- A live-buffer parity check: the last 11 sessions reproduce the full-history features to < 1e-6. Phase 3's ring buffer must hold ≥ 11 sessions, not 120 bars.
- Hand-built label cases.
- Charges checked against a hand calculation.
- Walk-forward embargo.
- Backtest fill and overlap rules.
- Loading mixed vendor formats (tz-aware, UTC, long-format, separate date and time columns).
