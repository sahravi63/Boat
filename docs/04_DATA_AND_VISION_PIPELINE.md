# 04 — Data Ingestion, Vision Pipeline & Interface Contracts

## 1. Ingestion Priority Hierarchy
To maximize signal accuracy while honoring screen-monitoring workflows, design the backend ingestion layer to support three modes in order of reliability:

1. **Tier 1 — Hybrid Mode (Recommended):** Extension monitors the screen to identify the active symbol/timeframe and render the HUD, while exact 1m/5m OHLCV bars stream into the backend via your broker's official read-only market data WebSocket (e.g., Kite Connect, Dhan, Fyers) or local historical sync.
2. **Tier 2 — DOM Data-Window Extraction:** On web charts where OHLCV values are rendered as accessible HTML text nodes in the legend bar, the content script reads those exact strings directly—eliminating OCR errors and cutting latency below 30 ms.
3. **Tier 3 — Pure Screen OCR Fallback:** When DOM text is locked inside an HTML5 `<canvas>` and no data feed is attached, the backend decodes the base64 JPEG screenshot, crops the calibrated `OHLC_HEADER` and `PRICE_AXIS` ROIs, applies grayscale + adaptive thresholding + upscaling, and runs fast numeric OCR with strict regex validation.

---

## 2. OCR Sanity & Outlier Rejection Rules
OCR engines occasionally drop a decimal point or misread a single digit (`2415.50` -> `24155.0`). The parser must enforce **three mandatory validation gates** before accepting any OCR-derived price into the rolling buffer:
1. **Regex Format Check:** Must match valid numeric currency formatting and satisfy `Low <= Open, Close <= High`.
2. **Tick-Jump Filter:** Reject any newly parsed LTP that deviates by more than `±2.5%` from the immediately preceding valid tick within a 5-second window (flag frame as unreadable rather than poisoning the feature buffer).
3. **Stale-Frame Detector:** Hash the cropped ROI region; if the chart is frozen or market is closed (identical pixel hash across multiple cycles), skip redundant inference.

---

## 3. Rolling Bar Aggregation Logic
Because screen polling occurs every 1–3 seconds while the ML model is trained on 1-minute or 5-minute candles:
* **Forming Bar vs. Closed Bar:** Maintain the current minute's live forming bar (`open`, running `high`, running `low`, latest `close`, cumulative `volume`) separately from the finalized closed-bar ring buffer (last 120 bars).
* **Evaluation Timing:** To prevent mid-candle whipsaw signals, configure the engine to either:
  * **Strict Mode (Recommended):** Trigger final ML scoring only in the last 3–5 seconds of a candle or immediately upon candle close.
  * **Continuous Mode:** Score on every update using the forming bar, but require higher confidence (`+0.05` buffer) and confirmation across two consecutive polls.

---

## 4. API Interface Contracts (Extension <-> Local Backend)

### Endpoint 1: `GET /health`
Returns server readiness, loaded model version, active timeframe, and number of tracked symbols.

### Endpoint 2: `POST /api/v1/analyze` (or WebSocket equivalent)

**Request Payload Schema:**
* `timestamp_ms` (integer): Client epoch timestamp in milliseconds.
* `tab_url` (string): Active chart URL for platform detection.
* `tab_title` (string): Browser tab title for symbol extraction.
* `timeframe` (string): `"1m"` or `"5m"`.
* `confidence_threshold` (float): User-configured threshold (e.g., `0.68`).
* `rois` (object): Normalized `(x1, y1, x2, y2)` calibration boxes.
* `dom_ohlcv` (object, optional): Exact `{open, high, low, close, volume}` if extracted from DOM.
* `image_base64` (string, optional): Compressed JPEG frame when Vision/OCR mode is active.

**Response Payload Schema:**
* `signal` (enum): `"BUY"`, `"HOLD"`, `"WARMING_UP"`, `"BLOCKED"`, or `"ERROR"`.
* `confidence` (float): Calibrated probability in `[0.0, 1.0]`.
* `symbol` (string): Active ticker symbol.
* `ltp` (float or null): Verified Last Traded Price.
* `entry` (float or null): Suggested limit/trigger entry price.
* `stop_loss` (float or null): Dynamic ATR-based stop-loss price.
* `target` (float or null): Dynamic ATR-based profit target price.
* `risk_reward` (float or null): Computed reward-to-risk ratio.
* `latency_ms` (float): Backend processing time for live telemetry.
* `reason` (string): Human-readable explanation or Risk Guard block message.
