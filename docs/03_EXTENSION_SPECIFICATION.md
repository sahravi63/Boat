# 03 — Chrome Extension Specification (Manifest V3)

## 1. Extension Architecture & Modules
The extension must follow Chrome Manifest V3 security and lifecycle rules and consist of four cleanly separated components:

1. **Manifest Configuration:** Declares minimal permissions (`activeTab`, `tabs`, `storage`, `scripting`) and restricts host access strictly to supported charting domains and `http://127.0.0.1:8000/*`.
2. **Background Service Worker:** Acts as the central controller. Manages the active monitoring timer, triggers tab capture or relays messages from the content script, sends payloads to the local Python server, and handles backend timeouts/reconnections.
3. **Content Script (Injected UI & DOM Bridge):**
   * Mounts all UI inside a **Shadow DOM** root so broker/TradingView CSS stylesheets never distort the HUD and the HUD never breaks host page styling.
   * Implements the interactive **ROI Calibration Overlay** and the **Live Signal HUD**.
4. **Popup Control Panel:** Compact control surface opened from the browser toolbar for starting/stopping monitoring and adjusting runtime thresholds.

---

## 2. Popup Control Panel Requirements
The popup must persist user settings in `chrome.storage.local` and expose:
* **Monitoring Toggle:** `Start Monitoring` / `Stop Monitoring` bound specifically to the currently active chart tab ID.
* **Capture / Poll Interval:** Numeric input in milliseconds (default: `2000 ms`; allowed range: `500 ms` to `10000 ms`).
* **Minimum Buy Confidence Threshold:** Numeric slider/input (default: `0.68`; allowed range: `0.55` to `0.90`).
* **Trading Mode Selector:** `Scalping (1m)` vs. `Intraday (5m)` (passed to backend to select the matching model artifact).
* **ROI Calibration Trigger:** Button that activates drag-to-select bounding box mode on the active chart tab.
* **Audio Alert Toggle:** Mute/unmute subtle chime for new `BUY` triggers.
* **Backend Health Indicator:** Live badge polling `/health` (`Connected`, `Model Missing`, or `Server Offline`).

---

## 3. Interactive ROI Calibration UX
Because every trader uses a different screen resolution, monitor scaling, and chart layout:
1. Clicking **Calibrate Regions** dims the active chart tab slightly and displays a crosshair cursor.
2. The user drags and saves up to three named boxes:
   * `OHLC_HEADER`: The top-left legend bar showing Open, High, Low, Close, and Volume numbers.
   * `PRICE_AXIS`: The right-hand Last Traded Price (LTP) highlight tag.
   * `CHART_CANVAS` (Optional): The main candlestick plotting region for visual pattern verification.
3. All coordinates must be saved as **normalized ratios `(x1, y1, x2, y2)` between `0.0` and `1.0`** relative to viewport width and height, keyed by hostname (e.g., `in.tradingview.com`, `kite.zerodha.com`). This makes calibration resilient to minor window resizes.

---

## 4. Floating Signal HUD Specification
The HUD must remain compact (approx. 250–280 px wide), draggable via its header bar, and collapsible to a minimal status pill.

### Required Display Fields
* **Header:** Bot name + Status Pill (`IDLE`, `WARMING UP`, `HOLD`, `BUY`, `BLOCKED`, `OFFLINE`).
* **Primary Signal Banner:** Highlighted green only when `signal == "BUY"` and all Risk Guard checks pass.
* **Calibrated Confidence Bar:** Visual progress meter showing `P(Buy_Win)` (e.g., `74.2%`).
* **Trade Plan Grid:**
  * `Detected Symbol & LTP`
  * `Suggested Entry`
  * `Stop-Loss (1.0 × ATR)` (highlighted soft red)
  * `Target (1.5 × ATR)` (highlighted soft green)
  * `Risk-Reward Ratio` (e.g., `1 : 1.5`)
* **Diagnostic Footer:** Single-line reason string (e.g., `"VWAP reclaim + volume surge"` or `"Blocked: Cooldown 42s remaining"`).

### Ergonomic & Safety Rules
* Use `pointer-events: auto` only on the HUD container itself; ensure no invisible backdrop blocks clicks on the underlying chart.
* Automatically pause capture when the monitored tab is no longer the active/visible tab to save CPU and prevent capturing unrelated websites.
