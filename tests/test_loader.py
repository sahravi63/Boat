import pandas as pd

from ml_pipeline.data_loader import load_directory, normalize_symbol
from ml_pipeline.synthetic import make_bars


def test_mixed_vendor_formats(tmp_path):
    stocks, idx = make_bars(n_symbols=3, n_sessions=45, seed=5)
    # 1) Kaggle-style per-symbol file, tz-aware strings
    a = stocks[stocks.symbol == "SYM00"].copy()
    a["date"] = a["ts"].dt.strftime("%Y-%m-%d %H:%M:%S") + "+05:30"
    a[["date", "open", "high", "low", "close", "volume"]].to_csv(tmp_path / "SYM00_minute.csv", index=False)
    # 2) long-format file with a Ticker column, UTC timestamps (yfinance style)
    b = stocks[stocks.symbol.isin(["SYM01", "SYM02"])].copy()
    b["Datetime"] = (b["ts"].dt.tz_localize("Asia/Kolkata").dt.tz_convert("UTC")).astype(str)
    b["Ticker"] = b["symbol"] + ".NS"
    b.rename(columns=str.title)[["Datetime", "Ticker", "Open", "High", "Low", "Close", "Volume"]] \
        .to_csv(tmp_path / "nse_5m_export.csv", index=False)
    # 3) index with zero volume, separate date + time columns
    i = idx.copy()
    i["date"], i["time"] = i["ts"].dt.strftime("%Y-%m-%d"), i["ts"].dt.strftime("%H:%M")
    i[["date", "time", "open", "high", "low", "close", "volume"]].to_csv(tmp_path / "NIFTY 50_minute.csv", index=False)

    s, ix = load_directory(tmp_path, timeframe_minutes=5, verbose=False)
    assert sorted(s.symbol.unique()) == ["SYM00", "SYM01", "SYM02"]
    assert ix is not None and ix.symbol.iloc[0] == "NIFTY50"
    first = s[s.symbol == "SYM01"].ts.min()
    assert first.strftime("%H:%M") == "09:15"          # UTC was converted back to IST
    assert s.groupby(["symbol", "session"]).size().max() == 75   # 5-minute bars


def test_normalize_symbol():
    assert normalize_symbol("RELIANCE.NS") == "RELIANCE"
    assert normalize_symbol("NIFTY 50_minute") == "NIFTY50"
    assert normalize_symbol("^NSEI") == "NSEI"
    assert normalize_symbol("M&M_minute") == "M&M"
