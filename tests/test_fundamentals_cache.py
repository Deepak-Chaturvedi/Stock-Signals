import datetime
import sqlite3
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from optimize_db import optimize_database
import refresh_stock_fundamentals as rsf


def _make_stock_details_db(tmp_path):
    db_path = str(tmp_path / "fund_test.db")
    conn = sqlite3.connect(db_path)
    pd.DataFrame([
        {"ISIN_NUMBER": "INE001A01018", "SYMBOL": "FRESH", "COMPANY_NAME": "Fresh Ltd", "EXCHANGE": "BOTH", "LISTING_DATE": "2010-01-01", "UPDATE_DATE": "2026-12-01", "SECTOR": "IT", "INDUSTRY": "Software", "PULSE_INDEX": "Nifty IT"},
        {"ISIN_NUMBER": "INE002A01018", "SYMBOL": "STALE", "COMPANY_NAME": "Stale Ltd", "EXCHANGE": "NSE", "LISTING_DATE": "2012-01-01", "UPDATE_DATE": "2026-12-01", "SECTOR": "Pharma", "INDUSTRY": "Drugs", "PULSE_INDEX": "Nifty Pharma"},
        {"ISIN_NUMBER": "INE003A01018", "SYMBOL": "NEWCO", "COMPANY_NAME": "NewCo Ltd", "EXCHANGE": "NSE", "LISTING_DATE": "2024-01-01", "UPDATE_DATE": "2026-12-01", "SECTOR": "Auto", "INDUSTRY": "Autos", "PULSE_INDEX": "Nifty Auto"},
        {"ISIN_NUMBER": "INE004A01018", "SYMBOL": "BSEONLY", "COMPANY_NAME": "BSE Only", "EXCHANGE": "BSE", "LISTING_DATE": "2015-01-01", "UPDATE_DATE": "2026-12-01", "SECTOR": None, "INDUSTRY": None, "PULSE_INDEX": None},
    ]).to_sql("STOCK_DETAILS", conn, index=False)
    conn.commit()
    conn.close()
    return db_path


def test_ensure_columns_and_ttl_refresh(tmp_path, monkeypatch):
    db_path = _make_stock_details_db(tmp_path)
    conn = sqlite3.connect(db_path)
    added = rsf.ensure_fundamental_columns(conn)
    assert set(added) == set(rsf.FUNDAMENTAL_COL_NAMES)
    # Idempotent second call adds nothing
    assert rsf.ensure_fundamental_columns(conn) == []

    today = datetime.date.today().strftime("%Y-%m-%d")
    old_date = (datetime.date.today() - datetime.timedelta(days=40)).strftime("%Y-%m-%d")
    conn.execute("UPDATE STOCK_DETAILS SET MCap=5000, Capitalization='Mid Cap', PE=20, PB=4, EPS=10, PS=3, debtToEquity=0.5, CashperShare=50, beta=1.1, META_UPDATED_DATE=? WHERE SYMBOL='FRESH'", (today,))
    conn.execute("UPDATE STOCK_DETAILS SET MCap=1000, META_UPDATED_DATE=? WHERE SYMBOL='STALE'", (old_date,))
    conn.commit()
    conn.close()

    fetched_calls = []

    class _FakeTicker:
        def __init__(self, sym):
            self.sym = sym
            fetched_calls.append(sym)
            self.info = {
                "marketCap": 25000 * 1e7,
                "trailingPE": 30.0,
                "priceToBook": 5.0,
                "trailingEps": 12.0,
                "priceToSalesTrailing12Months": 4.2,
                "debtToEquity": 40.0,
                "totalCashPerShare": 20.0,
                "beta": 0.9,
            }

    fake_yf = types.SimpleNamespace(Ticker=_FakeTicker)
    monkeypatch.setattr(rsf, "yf", fake_yf)

    stats = rsf.fetch_and_update_fundamentals(db_path, max_age_days=25, max_workers=2, pause_sec=0.0)
    assert stats["skipped"] == 1  # FRESH skipped
    assert stats["updated"] == 2  # STALE + NEWCO fetched (BSEONLY excluded)
    assert set(fetched_calls) == {"STALE.NS", "NEWCO.NS"}

    loaded = rsf.load_fundamentals_from_db(db_path, ["FRESH", "STALE", "NEWCO"]).set_index("SYMBOL")
    assert loaded.loc["FRESH", "MCap"] == 5000.0
    assert loaded.loc["STALE", "MCap"] == 25000.0
    assert loaded.loc["STALE", "Capitalization"] == "Large Cap"
    assert loaded.loc["STALE", "debtToEquity"] == 0.4
    assert loaded.loc["NEWCO", "META_UPDATED_DATE"] == today


def test_generate_ema_signals_uses_stock_details_cache(tmp_path, monkeypatch):
    # Ensure ema_signal imports cleanly even on Python 3.7 venv where real yfinance cannot import
    if "yfinance" not in sys.modules:
        sys.modules["yfinance"] = types.SimpleNamespace(Ticker=lambda s: None)
    import ema_signal

    db_path = _make_stock_details_db(tmp_path)
    today = datetime.date.today().strftime("%Y-%m-%d")
    conn = sqlite3.connect(db_path)
    rsf.ensure_fundamental_columns(conn)
    conn.execute(
        "UPDATE STOCK_DETAILS SET MCap=15000, Capitalization='Mid Cap', PE=25.0, PB=4.0, "
        "EPS=10.0, PS=3.5, debtToEquity=0.3, CashperShare=50.0, beta=1.05, META_UPDATED_DATE=? "
        "WHERE SYMBOL='FRESH'",
        (today,),
    )
    conn.commit()
    conn.close()

    # Build a synthetic series with a clean Golden cross (50ema crossing above 200ema) for FRESH
    dates = pd.date_range(end=datetime.date.today(), periods=60, freq="D")
    close = np.linspace(90.0, 120.0, 60)
    ema50 = np.linspace(95.0, 106.0, 60)
    ema200 = np.full(60, 102.0)
    vol = np.full(60, 10000.0)
    # Spike volume right on the crossover days so get_ema_signal's volume filter passes
    vol[35:45] = 35000.0
    vol[-5:] = 35000.0
    df = pd.DataFrame({
        "Date": dates,
        "Ticker": "FRESH.NS",
        "Symbol": "FRESH",
        "Open": close,
        "High": close + 5.0,
        "Low": close - 5.0,
        "Close": close,
        "Volume": vol,
        "50ema": ema50,
        "200ema": ema200,
        "7dv": pd.Series(vol).rolling(7, min_periods=1).mean().values,
        "30dv": pd.Series(vol).rolling(30, min_periods=1).mean().values,
    })

    # Fail loudly if Yahoo Finance is ever called for cached FRESH
    yahoo_calls = []

    def _boom_ticker(sym):
        yahoo_calls.append(sym)
        raise AssertionError("Should not call Yahoo Finance for cached symbol {}".format(sym))

    monkeypatch.setattr(rsf, "yf", types.SimpleNamespace(Ticker=_boom_ticker))

    long_df, short_df, ema_df = ema_signal.generate_ema_signals(
        df, analysis_period=45, vol_thresh=1.2, output_period=45, db_path=db_path
    )
    assert yahoo_calls == []
    assert not ema_df.empty
    row = ema_df[ema_df["Symbol"] == "FRESH"].iloc[0]
    assert row["MCap"] == 15000.0
    assert row["PE"] == 25.0
    assert row["PB"] == 4.0
    assert row["PBXPE"] == 100.0
    assert row["currentPrice"] == 120.0
    assert row["PricetoCash"] == 2.0  # round(120 / 50, 0) -> 2.0
    assert pd.notna(row["upFrom52wlow"])


def test_optimize_db_preserves_fundamental_columns(tmp_path):
    db_path = Path(_make_stock_details_db(tmp_path))
    today = datetime.date.today().strftime("%Y-%m-%d")
    conn = sqlite3.connect(str(db_path))
    rsf.ensure_fundamental_columns(conn)
    conn.execute(
        "UPDATE STOCK_DETAILS SET MCap=15000, Capitalization='Mid Cap', PE=25.0, META_UPDATED_DATE=? WHERE SYMBOL='FRESH'",
        (today,),
    )
    conn.commit()
    conn.close()

    optimize_database(db_path, backup_dir=tmp_path / "backups", skip_backup=True)

    conn2 = sqlite3.connect(str(db_path))
    r = conn2.execute("SELECT MCap, Capitalization, PE, META_UPDATED_DATE FROM STOCK_DETAILS WHERE SYMBOL='FRESH'").fetchone()
    conn2.close()
    assert r == (15000.0, "Mid Cap", 25.0, today)
