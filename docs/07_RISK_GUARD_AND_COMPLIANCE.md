# 07 — Risk Guardrails & SEBI 2026 Regulatory Compliance

## 1. Deterministic Risk Guard Layer
Machine learning models are probabilistic and do not understand market microstructure edge cases. A deterministic **Risk Guard** module must sit between the ML scorer and the browser HUD with absolute veto power over every `BUY` signal.

### Mandatory Veto Rules
1. **IST Session Window Filter:**
   * **Block `09:15 – 09:25 IST`:** Opening 10 minutes suffer from erratic bid-ask spreads, stale overnight orders, and unformed VWAP.
   * **Block `After 15:10 IST`:** Prevents entering scalps right before broker intraday auto-square-off (`15:15 – 15:20 IST`).
2. **Minimum Volatility Floor:** Block signals if `ATR_14 / LTP < 0.0008` (dead, sideways market where target cannot even clear brokerage and STT).
3. **Maximum Volatility Spike Cap:** Block signals if current candle range exceeds `4.0 × ATR_14` (sudden news spike or circuit-limit halt risk).
4. **Per-Symbol Cooldown:** Enforce a minimum `60 to 180 second` cooldown after a Buy alert fires on a symbol so the HUD does not spam repeated chimes on consecutive polls.
5. **Daily Alert / Trade Cap:** Hard cap at `10 – 15 signals per day` across all symbols to prevent overtrading during choppy sessions.
6. **Manual Daily Loss Kill-Switch:** Provide a one-click `Pause All Signals for Today` button in the extension popup if your personal daily loss limit (e.g., `-2%` of capital) is hit.

---

## 2. SEBI Retail Algorithmic Trading Compliance (Effective April 1, 2026)
Under SEBI's framework for **Safer Participation of Retail Investors in Algorithmic Trading** (mandatory across all Indian stock brokers from **1 April 2026**), understand the clear legal distinction between **Decision Support** and **Automated Execution**:

### Mode A: Alert / HUD Overlay Only (Recommended V1 Architecture)
* The extension monitors your screen, runs local ML scoring, and displays a visual alert (`BUY`, Entry, SL, Target).
* **You place every order manually** inside your broker's web/app interface.
* **Compliance Impact:** Manual orders placed directly by the trader in the broker's interface are **not** subject to API static-IP whitelisting or exchange algo ID registration.

### Mode B: Future Upgrade to Automated Broker API Execution (V2+)
If you later decide to connect your Python backend directly to a broker's order-placement API, you must comply with the mandatory April 2026 rules:
* **Whitelisted Static IP:** All API order requests must originate from a fixed static IP address registered with your broker (dynamic home IPs are rejected).
* **Daily OAuth + 2FA:** API sessions expire daily and require fresh 2FA authentication every trading day.
* **Exchange Algo ID & Rate Limit:** Orders are tagged with an exchange-issued Algo ID. Personal self-built algos executing below **10 orders per second per exchange** do not require separate strategy registration, provided they are used only for your own (or permitted close family) account and not offered commercially.
* **No Pure Market Orders:** Algo orders sent via API cannot use unrestricted Market order types (use Limit orders or Market Price Protection orders per exchange rules).
* **No Screen-Scraping Auto-Clickers:** Never build browser scripts that automatically click broker "Buy/Sell" buttons to bypass broker API controls—this violates broker terms of service and exchange regulations.
