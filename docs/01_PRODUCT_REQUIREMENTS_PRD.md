# 01 — Product Requirements Document (PRD)

## 1. Problem Statement
Active intraday and scalping traders on Indian markets (NSE/BSE equities and index F&O) face rapid decision fatigue when monitoring 1-minute to 5-minute charts across platforms like TradingView, Zerodha Kite, Dhan, Angel One, or Fyers. Manual chart scanning frequently leads to late entries, inconsistent stop-loss placement, and emotional overtrading during low-volatility chop.

## 2. Product Vision
Build a **local-first, privacy-preserving browser extension and companion ML inference engine** that monitors the trader's active charting screen, evaluates **Long-Only (Buy)** scalping and intraday setups in real time, and overlays clear, risk-managed trade parameters directly onto the chart.

## 3. Scope Boundaries

### In Scope (Version 1.0)
* **Direction:** Strictly **Long / Buy** setups (momentum breakouts, VWAP reclaims, pullback continuations).
* **Timeframes:** 1-minute and 3-minute (Scalping); 5-minute (Intraday momentum).
* **Execution Mode:** **Decision-Support / Alert HUD Only** (Human-in-the-Loop). The extension displays Entry, Stop-Loss, Target, Risk-Reward Ratio, and Calibrated Win Probability; the trader executes manually on their broker terminal.
* **Deployment:** 100% local execution (`localhost` / `127.0.0.1`) so chart screenshots, broker session data, and proprietary model weights never leave the user's machine.

### Out of Scope (Version 1.0)
* Unattended automated order placement via broker APIs (deferred until strategy profitability is proven and SEBI 2026 static-IP/API compliance is configured).
* Short-selling / Put-buying signal generation (can be added as an independent model in Version 2.0).
* Multi-user SaaS hosting or third-party signal broadcasting.

---

## 4. Core User Workflows

### Workflow A: First-Time Chart Calibration
1. Trader opens their preferred web charting platform (e.g., TradingView or Zerodha Kite).
2. Trader clicks the extension icon and selects **Calibrate Screen Regions**.
3. Trader drags bounding boxes over key chart areas (OHLC data header, active price scale, volume bar, or chart canvas) and saves the layout profile per domain.

### Workflow B: Live Market Monitoring
1. Trader starts the local Python inference server before market open (`09:15 IST`).
2. Trader opens a chart tab, sets the desired **Polling Interval** (e.g., 1–3 seconds) and **Minimum Confidence Threshold** (e.g., 68%), and clicks **Start Monitoring**.
3. A compact, draggable HUD appears in the top-right corner of the chart showing live connection health, detected symbol/LTP, and current state (`WARMING UP`, `HOLD`, or `BUY`).
4. When a validated Buy setup triggers, the HUD highlights green, displays exact ATR-derived Entry, Stop-Loss, and Target prices, and plays an optional non-intrusive audio chime.

### Workflow C: Offline Model Retraining
1. At the end of the trading week, the trader exports fresh 1m/5m historical OHLCV data.
2. The trader runs the offline ML training and walk-forward validation pipeline.
3. If the new model passes out-of-sample precision and cost-adjusted backtest gates, the serialized model artifact is promoted to the local inference server.

---

## 5. Non-Functional Requirements
* **End-to-End Latency:** Total cycle time from screen capture/tick arrival to HUD update must be **under 150 ms** on standard consumer hardware (CPU-only inference; no GPU required).
* **Zero Look-Ahead Bias:** Every live feature calculation must be mathematically identical to the offline training feature calculation.
* **Graceful Degradation:** If OCR fails to read a frame (e.g., due to a popup menu covering the chart) or if the local backend stops, the HUD must immediately switch to `DEGRADED / OFFLINE` status rather than displaying stale signals.
* **Zero DOM Interference:** The extension overlay must never intercept mouse clicks intended for broker Buy/Sell buttons or chart drawing tools.
