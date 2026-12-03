# 08 — Verification, Testing & Live Paper-Trading Protocol

Before risking real capital, your AI agents and QA workflow must verify the system across four strict testing stages.

---

## Stage 1: Zero Look-Ahead Bias Audit (Automated Unit Test)
* Take a 500-bar historical OHLCV slice and compute features at bar index `300`.
* Mutate all price and volume values from bar `301` to `500` randomly.
* Recompute features and assert that every single feature value at bar `300` is **bit-for-bit identical**. If any feature changes, you have data leakage (e.g., centered rolling windows or full-dataset scaling) that must be fixed immediately.

## Stage 2: Offline-to-Live Parity Check
* Feed 100 historical candles one-by-one into the live inference engine's rolling ring buffer.
* Compare the feature vector and predicted Buy probability at bar `100` against the offline batch training pipeline.
* Assert that differences are `< 1e-6`. Any mismatch means your live feature engine diverges from your trained model.

## Stage 3: Screen Capture, OCR & Latency Benchmark
* Run the extension against a live TradingView / Kite chart for 30 continuous minutes during market hours.
* Log every cycle to a local JSONL file (`timestamp`, `parsed_ltp`, `actual_broker_ltp`, `capture_ms`, `ocr_ms`, `inference_ms`, `total_ms`).
* **Acceptance Gate:**
  * 95th percentile end-to-end latency `< 150 ms`.
  * OCR/DOM numeric parse accuracy `>= 99.5%` (with 100% of remaining errors safely caught by the Tick-Jump outlier filter).

## Stage 4: 2-Week Live Paper-Trading Journal
Run the complete bot in live NSE market hours (`09:15 – 15:30 IST`) for **at least 10 full trading sessions** without real money, logging every `BUY` signal emitted by the HUD:
* Record: Date, Time (IST), Symbol, Signal Confidence, Entry Price (with simulated slippage), Stop-Loss, Target, Actual Outcome (`TP Hit`, `SL Hit`, `Time Exit`), and Net P&L after 2026 Indian charges.
* Compare **Live Paper Win Rate** against **Backtest Expected Win Rate**. Only consider small-size live manual trading if live paper results track within ~5% of your calibrated expectations.
