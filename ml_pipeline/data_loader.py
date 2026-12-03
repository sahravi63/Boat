"""Historical OHLCV loading for Kaggle datasets and your own exports.

Canonical frame (one row per closed bar, bar labelled by its START time):
    symbol | ts (naive IST) | open | high | low | close | volume | session (date)

Handles:
  * one-file-per-symbol folders (e.g. Kaggle NIFTY minute datasets, symbol = file name)
  * long files with a symbol/ticker column (e.g. yfinance / fetch_nse_data.py exports)
  * tz-aware timestamps (converted to Asia/Kolkata) or naive timestamps (assumed IST)
  * separate date + time columns
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

IST = "Asia/Kolkata"
CANON = ["symbol", "ts", "open", "high", "low", "close", "volume"]
_TS_CANDIDATES = ["ts", "datetime", "timestamp", "date_time", "date", "time"]
_SYM_CANDIDATES = ["symbol", "ticker", "tradingsymbol", "scrip", "name", "stock"]
INDEX_ALIASES = {"NIFTY50", "NIFTY", "NSEI", "CNXNIFTY"}


def normalize_symbol(raw: str) -> str:
    s = str(raw).upper()
    s = re.sub(r"\.(NS|BO|CSV|PARQUET)$", "", s)
    s = s.replace("^", "")
    s = re.sub(r"[_\- ]?(MINUTE|MIN|1MIN|5MIN|3MIN|1M|5M|3M|DATA|INTRADAY)$", "", s)
    return re.sub(r"[^A-Z0-9&]", "", s)


def to_ist_naive(values: pd.Series) -> pd.Series:
    """Parse timestamps; tz-aware -> converted to IST; naive -> assumed already IST."""
    if pd.api.types.is_datetime64_any_dtype(values):
        ts = values
    else:
        s = values.astype(str)
        has_offset = s.str.contains(r"[+-]\d\d:?\d\d$|Z$", regex=True).any()
        ts = pd.to_datetime(s, utc=has_offset, format="mixed", errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert(IST).dt.tz_localize(None)
    return ts


def _standardize(raw: pd.DataFrame, default_symbol: str | None) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    # yfinance sometimes writes "adj_close"; we only need plain close
    rename = {}
    for c in df.columns:
        if c in ("o", "open_price"):
            rename[c] = "open"
        elif c in ("h", "high_price"):
            rename[c] = "high"
        elif c in ("l", "low_price"):
            rename[c] = "low"
        elif c in ("c", "close_price", "ltp"):
            rename[c] = "close"
        elif c in ("v", "vol", "qty", "traded_qty"):
            rename[c] = "volume"
    df = df.rename(columns=rename)

    if "date" in df.columns and "time" in df.columns:
        df["ts"] = to_ist_naive(df["date"].astype(str) + " " + df["time"].astype(str))
    else:
        ts_col = next((c for c in _TS_CANDIDATES if c in df.columns), None)
        if ts_col is None:
            raise ValueError(f"no timestamp column in {list(df.columns)}")
        df["ts"] = to_ist_naive(df[ts_col])

    sym_col = next((c for c in _SYM_CANDIDATES if c in df.columns), None)
    if sym_col is not None:
        df["symbol"] = df[sym_col].map(normalize_symbol)
    elif default_symbol is not None:
        df["symbol"] = normalize_symbol(default_symbol)
    else:
        raise ValueError("no symbol column and no default symbol")

    for c in ("open", "high", "low", "close"):
        if c not in df.columns:
            raise ValueError(f"missing column {c}")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    out = df[CANON].copy()
    for c in ("open", "high", "low", "close", "volume"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    return out


def read_ohlcv_file(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        raw = pd.read_parquet(path)
    else:
        raw = pd.read_csv(path)
    if isinstance(raw.index, pd.DatetimeIndex):
        raw = raw.reset_index()
    return _standardize(raw, default_symbol=path.stem)


def clean(df: pd.DataFrame, session_open: str = "09:15", session_close: str = "15:30") -> pd.DataFrame:
    """Drop bad rows, keep regular session bars, add `session` date."""
    df = df.dropna(subset=["ts", "open", "high", "low", "close"])
    df = df[(df["close"] > 0) & (df["high"] >= df["low"])]
    # repair tiny OHLC inconsistencies instead of dropping (common in vendor data)
    df = df.assign(
        high=np.maximum.reduce([df["high"], df["open"], df["close"]]),
        low=np.minimum.reduce([df["low"], df["open"], df["close"]]),
        volume=df["volume"].fillna(0.0).clip(lower=0.0),
    )
    t = df["ts"].dt.strftime("%H:%M")
    df = df[(t >= session_open) & (t < session_close)]
    df = df.drop_duplicates(["symbol", "ts"], keep="last").sort_values(["symbol", "ts"])
    df = df.assign(session=df["ts"].dt.normalize())
    return df.reset_index(drop=True)


def resample(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Aggregate to `minutes` bars aligned to 09:15 (bar labelled by start time)."""
    if minutes == 1:
        return df
    # Shift so 09:15 sits on a bucket boundary, floor, then shift back.
    offset = pd.Timedelta(minutes=(9 * 60 + 15) % minutes)
    bucket = (df["ts"] - offset).dt.floor(f"{minutes}min") + offset
    g = df.assign(ts=bucket).groupby(["symbol", "ts"], sort=True)
    out = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                close=("close", "last"), volume=("volume", "sum")).reset_index()
    out["session"] = out["ts"].dt.normalize()
    return out


def infer_minutes(df: pd.DataFrame) -> int:
    d = df.groupby("symbol")["ts"].diff().dropna().dt.total_seconds() / 60
    return int(d.mode().iloc[0]) if len(d) else 1


def load_directory(
    root: str | Path,
    timeframe_minutes: int = 5,
    symbols: Iterable[str] | None = None,
    index_symbol: str | None = None,
    start: str | None = None,
    end: str | None = None,
    max_files: int | None = None,
    min_sessions: int = 40,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Recursively load every CSV/parquet under `root`.

    Returns (stocks, index_df). Series with all-zero volume are treated as
    indices: they are excluded from the tradeable universe; the one matching
    `index_symbol` (or a NIFTY 50 alias) is returned separately for context
    features.
    """
    root = Path(root)
    files = sorted([p for p in root.rglob("*") if p.suffix.lower() in (".csv", ".parquet")])
    want = {normalize_symbol(s) for s in symbols} if symbols else None
    idx_names = {normalize_symbol(index_symbol)} if index_symbol else INDEX_ALIASES
    frames, skipped, natives = [], [], set()
    for p in files:
        stem_sym = normalize_symbol(p.stem)
        if want is not None and stem_sym not in want and stem_sym not in idx_names:
            # a long-format file may still contain wanted symbols; only skip obvious per-symbol files
            if p.stat().st_size < 200_000_000 and not _maybe_long_format(p):
                continue
        try:
            df = read_ohlcv_file(p)
        except Exception as e:  # noqa: BLE001 - vendor files are messy; report and move on
            skipped.append((p.name, str(e)[:80]))
            continue
        if want is not None:
            df = df[df["symbol"].isin(want | idx_names)]
        if start:
            df = df[df["ts"] >= pd.Timestamp(start)]
        if end:
            df = df[df["ts"] < pd.Timestamp(end)]
        if not len(df):
            continue
        # clean + resample file by file so 1-minute history never sits in memory all at once
        df = clean(df)
        if df.empty:
            continue
        native = infer_minutes(df)
        if native > timeframe_minutes:
            skipped.append((p.name, f"{native}-minute data cannot make {timeframe_minutes}-minute bars"))
            continue
        natives.add(native)
        if native != timeframe_minutes:
            df = resample(df, timeframe_minutes)
        frames.append(df)
        if max_files and len(frames) >= max_files:
            break
    if not frames:
        raise FileNotFoundError(f"no usable OHLCV files under {root}; skipped={skipped[:5]}")
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(["symbol", "ts"], keep="last").sort_values(["symbol", "ts"]).reset_index(drop=True)
    native = min(natives)

    vol_sum = df.groupby("symbol")["volume"].sum()
    zero_vol = set(vol_sum[vol_sum <= 0].index)
    index_df = None
    idx_present = [s for s in df["symbol"].unique() if s in idx_names]
    if idx_present:
        index_df = df[df["symbol"] == idx_present[0]].reset_index(drop=True)
    stocks = df[~df["symbol"].isin(zero_vol | set(idx_names))]
    n_sess = stocks.groupby("symbol")["session"].nunique()
    stocks = stocks[stocks["symbol"].isin(n_sess[n_sess >= min_sessions].index)].reset_index(drop=True)

    if verbose:
        print(f"loaded {len(files)} files ({len(skipped)} skipped), native {native}m -> {timeframe_minutes}m")
        print(f"stocks: {stocks['symbol'].nunique()} symbols, {len(stocks):,} bars, "
              f"{stocks['session'].min():%Y-%m-%d} .. {stocks['session'].max():%Y-%m-%d}")
        print(f"index context: {idx_present[0] if idx_present else 'none found'}; "
              f"zero-volume series excluded: {sorted(zero_vol)[:10]}")
    return stocks, index_df


def top_liquid(stocks: pd.DataFrame, n: int) -> pd.DataFrame:
    """Keep the n symbols with the highest median daily turnover (close x volume)."""
    daily = (stocks.assign(tv=stocks["close"] * stocks["volume"])
             .groupby(["symbol", "session"])["tv"].sum().groupby("symbol").median())
    keep = daily.sort_values(ascending=False).index[:n]
    return stocks[stocks["symbol"].isin(keep)].reset_index(drop=True)


def _maybe_long_format(p: Path) -> bool:
    try:
        head = pd.read_csv(p, nrows=2) if p.suffix.lower() == ".csv" else pd.read_parquet(p).head(2)
    except Exception:  # noqa: BLE001
        return False
    cols = {str(c).strip().lower() for c in head.columns}
    return bool(cols & set(_SYM_CANDIDATES))
