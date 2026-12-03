# 05 — Machine Learning Model & Feature Engineering Specification

## 1. Why Standard Next-Bar Prediction Fails
Predicting simply whether `Close[t+5] > Close[t]` produces noisy, unprofitable scalping models because:
* A trade may rise +0.3% after 5 minutes but dip -0.5% in minute 2—triggering a real-world stop-loss.
* Fixed percentage targets (e.g., +0.5%) do not adapt to changing market volatility across calm mid-day sessions vs. volatile opening hours.

---

## 2. Target Labeling: Long-Only Triple-Barrier Method
Use the **Triple-Barrier Method** on historical 1-minute and 5-minute OHLCV datasets to define realistic Buy setups:

* **Dynamic Volatility Unit:** Compute `ATR(14)` at bar `t`.
* **Upper Profit Barrier (Take-Profit):** `Entry + (1.5 × ATR_14)`
* **Lower Stop Barrier (Stop-Loss):** `Entry - (1.0 × ATR_14)`
* **Vertical Time Barrier (Max Holding Period):** `15 bars` (15 minutes on a 1m chart; 75 minutes on a 5m chart).

**Labeling Rule:**
* Assign **`1` (Successful Buy)** if and only if future bar highs touch or exceed the Upper Profit Barrier **before** future bar lows touch or breach the Lower Stop Barrier, and **within** the Vertical Time Barrier.
* Assign **`0` (No Trade / Failure)** if the Lower Stop Barrier is hit first OR if the Vertical Time Barrier expires without hitting the target.
* **Conservative Intrabar Tie-Breaker:** If a single future candle touches both the Upper and Lower barriers, always label it **`0`** (assume stop-loss was hit first).

---

## 3. Causal, Stationary Feature Set
Never feed raw price levels (like `Close = 24500`) directly into tree models—the model will overfit to historical price regimes. Every feature must be **scale-invariant (normalized)** and **strictly causal (computed using only data up to bar `t`)**:

| Category | Feature Name | Conceptual Definition |
| :--- | :--- | :--- |
| **Short-Term Momentum** | `ret_1`, `ret_3`, `ret_5` | 1-, 3-, and 5-bar percentage returns |
| **Trend Alignment** | `ema9_dist`, `ema21_dist` | `(Close - EMA) / Close` for fast and medium EMAs |
| **Trend Slope** | `ema_cross_norm` | `(EMA_9 - EMA_21) / ATR_14` |
| **Institutional Anchor** | `vwap_zscore` | `(Close - Session_VWAP) / ATR_14` |
| **VWAP Reclaim** | `vwap_reclaim_flag` | Binary indicator if Close crossed above Session VWAP within last 3 bars |
| **Exhaustion / Oscillator** | `rsi_7`, `rsi_14` | Fast and standard Relative Strength Index |
| **Volatility Regime** | `atr_pct` | `ATR_14 / Close` (filters dead vs. active markets) |
| **Volume Confirmation** | `rel_volume_20` | `Current_Volume / Rolling_Mean_Volume(20)` |
| **Candle Microstructure** | `body_ratio` | `(Close - Open) / (High - Low)` (measures conviction) |
| **Rejection Wick** | `upper_wick_ratio` | `(High - max(Open, Close)) / (High - Low)` (detects overhead supply) |
| **Indian Session Context** | `mins_since_open` | Minutes elapsed since `09:15 IST` (captures opening/lunch/closing seasonality) |
| **Opening Range** | `orb_15m_breakout` | Distance of Close above/below the 09:15–09:30 IST high/low normalized by ATR |

---

## 4. Model Selection, Validation & Calibration
* **Primary Model Architecture:** Gradient Boosted Decision Trees (**LightGBM** or **XGBoost**). Tree ensembles outperform deep neural networks on noisy tabular OHLCV features, require minimal hyperparameter tuning, and execute in under 5 ms on CPU.
* **Validation Scheme (Purged Walk-Forward CV):**
  * **Strictly prohibit** random train/test splits or standard k-fold CV (causes severe temporal leakage).
  * Use expanding-window `TimeSeriesSplit` (minimum 5 folds) with an **Embargo Gap of at least 20 bars** between the end of each training fold and the start of each validation fold so overlapping Triple-Barrier windows never bleed future labels across the boundary.
* **Probability Calibration:** Raw gradient-boosted tree scores are often overconfident. Wrap the final classifier in **Platt/Sigmoid or Isotonic Calibration** on out-of-fold predictions so that a predicted score of `0.70` genuinely reflects ~70% empirical target-hit accuracy.
* **Artifact Packaging:** Serialize the calibrated model together with its exact ordered list of feature names, training date range, timeframe tag, and optimal probability threshold into a single versioned artifact file.
