# 02 — System Architecture & Latency Engineering

## 1. Core Architectural Principle: The Hybrid Screen + Data Model
Relying purely on pixel-based computer vision (taking screenshots of candlesticks and trying to predict prices from raw pixels alone) is fragile for scalping:
* Browser zoom changes, dark/light theme toggles, overlapping indicators, and mouse crosshairs corrupt raw pixel features.
* Full-frame OCR introduces 200–500 ms latency and occasional digit misreads (e.g., reading `24150` as `24158`), which destroys indicator accuracy.

**Recommended Hybrid Architecture:**
1. **Browser Extension (Eyes & HUD):** Monitors which chart tab/symbol is active, captures tightly cropped Regions of Interest (ROIs) or reads structured DOM data-window elements, and renders the floating Buy-signal HUD.
2. **Local Inference Server (Brain):** Receives structured context + optional visual crops, maintains a rolling in-memory ring buffer of exact OHLCV bars (hydrated via broker historical/WebSocket feed, DOM text readout, or local CSV sync), computes exact numerical features, runs tabular ML inference, and enforces risk rules.

---

## 2. System Topology Diagram

```text
+-----------------------------------------------------------------------+
|  CHROME BROWSER (TradingView / Zerodha Kite / Dhan / Angel One)       |
|                                                                       |
|  +-------------------------+       +-------------------------------+  |
|  | Content Script (HUD)    |<------| Extension Service Worker      |  |
|  | - Floating Signal Card  |       | - Polling Timer / Lifecycle   |  |
|  | - Drag ROI Calibrator   |------>| - Tab Capture / DOM Bridge    |  |
|  | - Audio Alert Trigger   |       | - Localhost IPC Client        |  |
|  +-------------------------+       +---------------+---------------+  |
+----------------------------------------------------|------------------+
                                                     | HTTP POST / WebSocket
                                                     | (127.0.0.1:8000)
                                                     v
+-----------------------------------------------------------------------+
|  LOCAL PYTHON INFERENCE SERVER (FastAPI / Uvicorn)                    |
|                                                                       |
|  [1. Vision & Context Parser]                                         |
|      - Decodes cropped ROI frames / validates DOM or WebSocket ticks  |
|      - Sanity-checks LTP against previous tick (spike rejection)      |
|                           |                                           |
|                           v                                           |
|  [2. Per-Symbol Rolling State Buffer]                                 |
|      - In-memory ring buffer (last 120 bars per active symbol)        |
|      - Updates forming candle & locks closed candle on bar boundary   |
|                           |                                           |
|                           v                                           |
|  [3. Causal Feature Engine & Calibrated ML Scorer]                    |
|      - Computes VWAP distance, EMA spreads, RSI, ATR, Volume Ratio    |
|      - Outputs calibrated P(Buy_Win) + dynamic Entry / SL / Target    |
|                           |                                           |
|                           v                                           |
|  [4. Deterministic Risk Guard]                                        |
|      - IST session window check (09:25 - 15:10)                       |
|      - Minimum ATR volatility floor, cooldown timer, daily cap        |
+-----------------------------------------------------------------------+
```

---

## 3. Target Latency Budget (Per Cycle)

| Stage | Target Budget | Optimization Guideline |
| :--- | :--- | :--- |
| Tab Capture / DOM Read | 20 – 40 ms | Use JPEG quality 70–75 or read DOM text directly when available |
| Localhost IPC Transfer | 2 – 5 ms | Keep persistent WebSocket or HTTP Keep-Alive to `127.0.0.1` |
| ROI Crop & Fast OCR (if used) | 35 – 65 ms | Crop strictly to numeric header box before running lightweight OCR |
| Feature Update + ML Inference | 5 – 12 ms | Use tree-based tabular inference (LightGBM/ONNX) on CPU |
| Risk Guard + HUD Render | 5 – 10 ms | Update only changed DOM text nodes inside Shadow DOM |
| **Total End-to-End Latency** | **< 135 ms** | Well within 1-minute / 3-minute scalping tolerances |

---

## 4. Recommended Technology Stack (For Your AI Agents)

| Layer | Recommended Stack | Rationale |
| :--- | :--- | :--- |
| Browser Extension | Chrome Manifest V3, Vanilla JS/TS, Shadow DOM | Zero framework bloat, CSS isolation from broker pages |
| Local API Server | Python 3.11+, FastAPI, Uvicorn, Pydantic | Async I/O, strict schema validation, native WebSocket support |
| Vision / OCR (Optional) | OpenCV + RapidOCR / PaddleOCR | Fast CPU-only numeric recognition on cropped ROIs |
| Feature & ML Engine | Pandas, NumPy, LightGBM, Scikit-Learn, Joblib | Fast tabular training, native missing-value handling, <5ms inference |
| Configuration & Logging | YAML config + Structured JSONL trade/signal logs | Easy post-market auditing and latency analysis |
