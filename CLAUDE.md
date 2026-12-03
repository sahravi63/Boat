You are building a local-first Intraday & Scalping Buy-Position Prediction Browser Extension for Indian markets (NSE/BSE). All architectural decisions, data contracts, ML specifications, cost models, and risk rules are strictly defined in the `docs/` directory (`01` through `08`). Never invent shortcuts that violate zero look-ahead bias, never bypass the Risk Guard layer, and never implement automated browser button-clicking on broker portals. Keep all execution Human-in-the-Loop (HUD Alerts Only). Write clean, modular, type-annotated code with automated unit tests for every phase.

Project specifics:
- Phases 1-2 live in `ml_pipeline/`; all tunables are in `ml_pipeline/config.py` and are saved inside the model artifact.
- The live server (Phase 3) must reuse `ml_pipeline.features.compute_symbol_features` on a buffer of >= `required_history_sessions()` sessions; do not reimplement features.
- After changing `ml_pipeline/`, run `python -m pytest -q` and `python scripts/build_kaggle_notebook.py`.
