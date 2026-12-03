# 09 — AI Agent Orchestration & Phased Handoff Prompts

Copy the **Master System Context** into your AI coding agent's rules file (e.g., `.cursorrules`, `CLAUDE.md`, or custom instructions), then run **Phases 1 through 6** sequentially. Do not proceed to the next phase until all acceptance criteria for the current phase pass.

---

## Master System Context (Give to All AI Agents)
> "You are building a local-first Intraday & Scalping Buy-Position Prediction Browser Extension for Indian markets (NSE/BSE). All architectural decisions, data contracts, ML specifications, cost models, and risk rules are strictly defined in the `docs/` directory (`01` through `08`). Never invent shortcuts that violate zero look-ahead bias, never bypass the Risk Guard layer, and never implement automated browser button-clicking on broker portals. Keep all execution Human-in-the-Loop (HUD Alerts Only). Write clean, modular, type-annotated code with automated unit tests for every phase."

---

## Phase 1: Project Scaffolding & Causal Feature/Labeling Engine
**Prompt:**
> "Read `docs/02_SYSTEM_ARCHITECTURE.md` and `docs/05_ML_MODEL_AND_FEATURE_SPEC.md`. Scaffold the repository directory structure for `extension/`, `backend/`, and `ml_pipeline/`. Implement the historical OHLCV loader, the strictly causal feature engineering module (all 13 normalized features including IST session context and VWAP Z-score), and the Long-Only Triple-Barrier labeling engine (`+1.5 ATR` TP, `-1.0 ATR` SL, `15-bar` vertical barrier, conservative intrabar stop-first rule). Write an automated unit test verifying zero look-ahead bias as specified in `docs/08_TESTING_AND_PAPER_TRADING.md` Stage 1."

**Acceptance Gate:** All unit tests pass, including the future-mutation zero-leakage test, on both synthetic and sample 1m CSV data.

---

## Phase 2: Walk-Forward Training, Calibration & 2026 Cost-Aware Backtester
**Prompt:**
> "Read `docs/05_ML_MODEL_AND_FEATURE_SPEC.md` and `docs/06_BACKTESTING_AND_COST_MODEL.md`. Build the LightGBM training pipeline using expanding-window `TimeSeriesSplit` (5 splits, 20-bar embargo gap) and probability calibration (`CalibratedClassifierCV`). Export a versioned model artifact containing the calibrated model, exact feature list, and metadata. Next, build the non-overlapping backtester incorporating the exact 2026 Indian equity intraday and F&O transaction cost schedule (brokerage, 2026 STT rates, exchange fees, stamp duty, GST, and configurable slippage) with a forced `15:15 IST` square-off and performance breakdown by IST hour."

**Acceptance Gate:** Training script exports a valid model artifact; backtester outputs Profit Factor, Win Rate, Max Drawdown, and hourly breakdown without runtime errors.

---

## Phase 3: Local FastAPI Inference Server & Risk Guard
**Prompt:**
> "Read `docs/02_SYSTEM_ARCHITECTURE.md`, `docs/04_DATA_AND_VISION_PIPELINE.md`, and `docs/07_RISK_GUARD_AND_COMPLIANCE.md`. Build the local FastAPI server (`127.0.0.1:8000`) with `/health` and `/api/v1/analyze` endpoints. Implement the per-symbol 120-bar rolling state buffer, live feature computation, calibrated model scorer, and deterministic Risk Guard (IST `09:25–15:10` window, minimum ATR floor, spike cap, per-symbol cooldown, and daily cap). Write the Stage 2 Offline-to-Live Parity unit test confirming live buffer features match batch features within `1e-6`."

**Acceptance Gate:** Parity test passes (`< 1e-6` diff), Risk Guard unit tests verify every veto condition, and `/health` responds in `< 5 ms`.

---

## Phase 4: Vision / OCR & DOM Parsing Layer
**Prompt:**
> "Read `docs/04_DATA_AND_VISION_PIPELINE.md`. Implement the hybrid frame/data parser in the backend. Prioritize structured `dom_ohlcv` payloads when provided, and implement the OpenCV ROI cropper + lightweight OCR fallback with regex validation, tick-jump outlier rejection (`±2.5%`), and stale-frame hashing. Add structured JSONL telemetry logging for per-stage latency."

**Acceptance Gate:** Parser accurately extracts numeric OHLCV from sample chart crops, rejects corrupted/spiked prices cleanly, and logs latency under 100 ms per frame.

---

## Phase 5: Chrome Extension (Manifest V3), ROI Calibrator & HUD Overlay
**Prompt:**
> "Read `docs/03_EXTENSION_SPECIFICATION.md`. Build the Chrome Manifest V3 extension (`manifest.json`, background service worker, Shadow DOM content script, and popup control panel). Implement the drag-to-select ROI calibration overlay saving normalized `(x1, y1, x2, y2)` coordinates per domain in `chrome.storage.local`, the draggable glassmorphic signal HUD with confidence bar and Entry/SL/Target grid, automatic pause when the tab loses focus, and optional WebAudio chime on `BUY` triggers."

**Acceptance Gate:** Extension loads cleanly in `chrome://extensions` with zero console errors, ROI boxes persist across page reloads, HUD renders inside Shadow DOM without blocking chart clicks, and live updates stream smoothly from `127.0.0.1:8000`.

---

## Phase 6: End-to-End Integration & Paper-Trading Telemetry
**Prompt:**
> "Read `docs/08_TESTING_AND_PAPER_TRADING.md`. Add a paper-trading journal logger to the backend that records every emitted `BUY` signal with entry, SL, target, and latency metrics into a daily CSV/JSONL report. Create a startup verification script that checks model availability, server health, and extension connectivity before market open."

**Acceptance Gate:** Full end-to-end dry run completes with 95th percentile latency `< 150 ms` and cleanly formatted paper-trading logs ready for live market observation.
