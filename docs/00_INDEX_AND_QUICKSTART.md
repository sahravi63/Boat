# Intraday & Scalping Screen-Monitoring Bot — Master Documentation Pack

## Purpose of This Package
This documentation pack contains **zero implementation code**. It is a complete engineering specification, Product Requirements Document (PRD), machine learning design guide, and AI agent execution playbook designed so you can build your own **Intraday & Scalping Buy-Position Prediction Browser Extension** from scratch using AI coding agents (such as Cursor, Claude Code, Windsurf, or Cline).

---

## Document Map

| File | Focus Area | Primary Audience |
| :--- | :--- | :--- |
| `01_PRODUCT_REQUIREMENTS_PRD.md` | Goals, scope, user workflows, and hard constraints | You & Lead AI Agent |
| `02_SYSTEM_ARCHITECTURE.md` | Hybrid screen + data architecture, IPC topology, latency budgets | System Architect Agent |
| `03_EXTENSION_SPECIFICATION.md` | Chrome Manifest V3 design, ROI calibration UX, floating HUD spec | Frontend / Extension Agent |
| `04_DATA_AND_VISION_PIPELINE.md` | Screen capture, OCR/DOM extraction, rolling buffers, payload schemas | Vision & Data Agent |
| `05_ML_MODEL_AND_FEATURE_SPEC.md` | Triple-Barrier Labeling, causal features, walk-forward CV, calibration | ML / Quant Agent |
| `06_BACKTESTING_AND_COST_MODEL.md` | 2026 Indian NSE/BSE transaction cost simulation & performance gates | Quant Validation Agent |
| `07_RISK_GUARD_AND_COMPLIANCE.md` | Intraday risk filters, kill switches, and SEBI 2026 retail algo rules | Risk & Compliance Review |
| `08_TESTING_AND_PAPER_TRADING.md` | Leakage checks, latency audits, OCR accuracy tests, paper trading log | QA & Live Ops |
| `09_AI_AGENT_WORKFLOW_PROMPTS.md` | Master agent rules and 6 phased handoff prompts with acceptance gates | Your Daily Workflow |

---

## How to Use With AI Coding Agents
1. **Unzip this folder** into the root directory of your new empty project repository (e.g., `my-scalp-bot/docs/`).
2. **Initialize your agent context** by pointing your AI agent to `00_INDEX_AND_QUICKSTART.md` and `01_PRODUCT_REQUIREMENTS_PRD.md` first.
3. **Execute one phase at a time** using the exact prompts in `09_AI_AGENT_WORKFLOW_PROMPTS.md`. Never ask an AI agent to generate the entire extension, backend, and ML pipeline in a single prompt—enforce the acceptance criteria at the end of each phase before moving to the next.
4. **Keep Human-in-the-Loop enabled** during all development, backtesting, and initial live-market paper trading.
