# 06 — Cost-Aware Backtesting & Indian Market Friction Model

## 1. Why Backtests Lie in Scalping
A 1-minute scalping model that looks wildly profitable before transaction costs frequently loses money live. Because scalping captures small percentage moves (`0.2% – 0.6%`), statutory taxes, brokerage, and bid-ask slippage can consume 40%–80% of gross profits.

---

## 2. Mandatory Indian Market Cost Schedule (2026 Rates)
Your backtester must explicitly deduct the following realistic round-trip execution costs on every simulated trade (updated for post-April 2026 Indian STT rules):

| Cost Component | Equity Intraday (NSE/BSE) | Equity Futures | Equity / Index Options |
| :--- | :--- | :--- | :--- |
| **Brokerage** | Flat ₹20 per executed order (or 0.03%, whichever lower) | Flat ₹20 per order | Flat ₹20 per order |
| **STT (Securities Transaction Tax)** | **0.025%** on Sell side only | **0.05%** on Sell side only (effective Apr 2026) | **0.15%** on Sell premium (effective Apr 2026) |
| **Exchange Txn Charges** | ~0.00297% – 0.00325% on turnover | ~0.00173% – 0.0019% | ~0.035% – 0.05% on premium |
| **SEBI Turnover Fee** | ₹10 per crore (0.0001%) | ₹10 per crore | ₹10 per crore |
| **Stamp Duty** | 0.003% on Buy side | 0.002% on Buy side | 0.003% on Buy side |
| **GST** | 18% on (Brokerage + Exchange + SEBI fees) | 18% on fees | 18% on fees |
| **Simulated Slippage** | Minimum **0.03% – 0.05%** per side (1–2 ticks) | Minimum 1–2 ticks per side | Minimum 0.2% – 0.5% of premium per side |

> **Rule of Thumb:** Verify your broker's exact current fee schedule before finalizing backtest parameters, and always test with **1.5× your expected slippage** as a stress test.

---

## 3. Backtester Simulation Rules
1. **No Overlapping Positions:** Once a `BUY` entry triggers, ignore new Buy signals on that same symbol until the active position exits via Take-Profit, Stop-Loss, or the Vertical Time Barrier.
2. **Next-Bar Open / Realistic Fill:** Never assume you get filled at the exact close price of the signal candle without slippage; simulate entry at `Close[t] + slippage` or `Open[t+1] + slippage`.
3. **Forced Intraday Square-Off:** Automatically close any open simulated position at `15:15 IST` at market close price minus slippage.

---

## 4. Promotion Gates (Before Live Paper Trading)
Do not deploy a trained model to the extension unless its **out-of-sample, post-cost** backtest meets all minimum thresholds across at least 3–6 months of unseen data:
* **Profit Factor (Gross Profit / Gross Loss):** `>= 1.35` after all taxes and slippage.
* **Net Win Rate (at 1 : 1.5 R:R):** `>= 48%` (break-even before costs is 40%; extra margin covers friction).
* **Maximum Drawdown:** `< 10%` of allocated intraday capital.
* **Time-of-Day Stability:** Profitability must not come from just one lucky week or a single outlier event day; inspect performance broken down by month and by IST hour (`09:25–11:00`, `11:00–13:30`, `13:30–15:10`).
