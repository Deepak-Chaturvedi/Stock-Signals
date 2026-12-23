import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from export_web_data import _load_benchmark_series, export_web_data
from get_stocks_data import (
    apply_incremental_delivery_ema,
    compute_delivery_emas,
    parse_nse_mto_text,
)
from signal_returns import REDUNDANT_RETURN_COLS, calculate_returns


def test_parse_nse_mto_text_filters_eq_series():
    sample = "\n".join([
        "10,20261218,001,1",
        "20,1,RELIANCE,EQ,1000,550,55.00",
        "20,2,SBIN,BE,1000,800,80.00",
        "20,3,TCS,EQ,500,300,60.25",
    ])
    parsed = parse_nse_mto_text(sample)
    assert parsed == {"RELIANCE": 55.0, "TCS": 60.25}


def test_compute_delivery_emas_and_idempotent_incremental():
    history = [
        ("2026-12-01", {"AAA": 40.0, "BBB": 50.0}),
        ("2026-12-02", {"AAA": 50.0, "BBB": 50.0}),
        ("2026-12-03", {"AAA": 60.0}),
    ]
    df = compute_delivery_emas(history).set_index("Symbol")
    assert df.loc["AAA", "Delivery_Pct"] == 60.0
    assert df.loc["AAA", "Deliv_Days"] == 3
    assert df.loc["AAA", "Deliv_Updated_Date"] == "2026-12-03"
    # Manual check for AAA EMA5: 40 -> 2/6*50+4/6*40=43.3333 -> 2/6*60+4/6*43.3333=48.8889
    assert np.isclose(df.loc["AAA", "Deliv_EMA5"], 48.89, atol=0.01)
    assert df.loc["AAA", "Deliv_Spike"] == round(60.0 / df.loc["AAA", "Deliv_EMA20"], 2)

    # Incremental update on SAME date must be a no-op (idempotent)
    sp = df.reset_index().rename(columns={"Symbol": "SYMBOL"})
    same_day = apply_incremental_delivery_ema(sp, {"AAA": 99.0}, "2026-12-03")
    aaa_same = same_day[same_day["SYMBOL"] == "AAA"].iloc[0]
    assert aaa_same["Delivery_Pct"] == 60.0
    assert aaa_same["Deliv_Days"] == 3

    # Incremental update on NEWER date updates EMA5/20/50 and increments days
    next_day = apply_incremental_delivery_ema(sp, {"AAA": 70.0}, "2026-12-04")
    aaa_next = next_day[next_day["SYMBOL"] == "AAA"].iloc[0]
    assert aaa_next["Delivery_Pct"] == 70.0
    assert aaa_next["Deliv_Days"] == 4
    assert aaa_next["Deliv_Updated_Date"] == "2026-12-04"
    expected_e5 = (2.0 / 6.0) * 70.0 + (4.0 / 6.0) * df.loc["AAA", "Deliv_EMA5"]
    assert np.isclose(aaa_next["Deliv_EMA5"], expected_e5, atol=0.02)


def test_signal_returns_omits_redundant_cols_and_keeps_required():
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    closes = [100.0 + i * 0.5 for i in range(100)]
    merged = pd.DataFrame({
        "Symbol": ["AAA"] * 100,
        "Signal_date": [dates[0]] * 100,
        "Signal_Type": ["Steady Accumulation"] * 100,
        "Signal_Price": [100.0] * 100,
        "Updated_Signal_Price": [100.0] * 100,
        "Signal_Rank": [1] * 100,
        "Date": dates,
        "Price": closes,
        "20ema": closes,
    })
    out = calculate_returns(merged)
    for col in REDUNDANT_RETURN_COLS:
        assert col not in out.columns, f"Unexpected redundant column: {col}"
    assert "ret_sinceSignal_max_price" in out.columns
    assert "ret_sinceSignal_perc" in out.columns
    assert "ret_1m" in out.columns
    assert "ret_1m_max" in out.columns
    assert "ret_1m_dd" in out.columns


def test_export_web_data_includes_benchmark_and_delivery_emas(tmp_path):
    db_path = tmp_path / "test.db"
    out_dir = tmp_path / "out"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE MARKET_INDEX_HISTORY (
            Ticker TEXT, Index_Name TEXT, Category TEXT, Date TEXT,
            Open REAL, High REAL, Low REAL, Close REAL, Volume REAL
        )
        """
    )
    conn.executemany(
        "INSERT INTO MARKET_INDEX_HISTORY VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("^NSEI", "Nifty 50", "BROAD", "2026-01-01", 20000, 20000, 20000, 20000.0, 0),
            ("^CRSLDX", "Nifty 500", "CAP_TIER", "2026-01-01", 18000, 18000, 18000, 18000.0, 0),
            ("^NSEI", "Nifty 50", "BROAD", "2026-01-02", 20100, 20100, 20100, 20100.0, 0),
            # Intentionally omit Nifty 500 on 2026-01-02 to verify forward-fill
        ],
    )
    conn.execute(
        """
        CREATE TABLE SIGNAL_RECOMMENDATIONS (
            Priority_Rank INT, Symbol TEXT, Company_Name TEXT, Signal_Type TEXT,
            Signal_Date TEXT, Days_Since_Signal INT, Signal_Price REAL,
            Entry_Zone_Low REAL, Entry_Zone_High REAL, EMA20_Price REAL,
            Pct_Above_EMA20 REAL, Climax_Warning INT, Sequence_Tag TEXT,
            Current_Price REAL, Return_Since_Signal_Pct REAL, Best_Horizon TEXT,
            Confidence_Score REAL, Action TEXT, Trade_Status TEXT,
            Target1_Price REAL, Expected_Profit_Pct REAL, Stop_Loss_Price REAL,
            Expected_Loss_Pct REAL, Trail_Stop_Pct REAL, RR_Ratio REAL,
            Max_Hold_Days INT, Expected_Net_Return_Pct REAL, Prob_Profit_Pct REAL,
            Position_Size_Hint TEXT, Score_1M REAL, Score_3M REAL, Score_6M REAL,
            Action_1M TEXT, Action_3M TEXT, Action_6M TEXT,
            Status_1M TEXT, Status_3M TEXT, Status_6M TEXT,
            Target1_1M REAL, Target1_3M REAL, Target1_6M REAL,
            SL_1M REAL, SL_3M REAL, SL_6M REAL,
            Exp_Net_1M REAL, Exp_Net_3M REAL, Exp_Net_6M REAL,
            Prior_Signals_Count INT, Market_Breadth_Regime TEXT,
            Breadth_WR_1M_Pct REAL, Stage2_Trend INT, Pct_From_52WH REAL,
            VCR_10_50 REAL, Live_RSI50 REAL, AD_Trend_Up INT,
            Delivery_Pct REAL, Deliv_EMA5 REAL, Deliv_EMA20 REAL,
            Deliv_EMA50 REAL, Deliv_Spike REAL, Archetype_Match INT,
            Hist_Win_Rate_1M_Pct REAL, Rationale TEXT
        )
        """
    )
    conn.execute(
        "CREATE TABLE STOCK_PRICES (SYMBOL TEXT, Close REAL, Date TEXT)"
    )
    conn.execute("INSERT INTO STOCK_PRICES VALUES ('AAA', 110.0, '2026-01-02')")
    conn.commit()

    bs = _load_benchmark_series(conn.cursor())
    conn.close()
    assert bs == {
        "dates": ["2026-01-01", "2026-01-02"],
        "Nifty 50": [20000.0, 20100.0],
        "Nifty 500": [18000.0, 18000.0],
    }

    export_web_data(db_path=db_path, out_dir=out_dir)
    import json
    core = json.loads((out_dir / "web_core.json").read_text(encoding="utf-8"))
    assert core["benchmarkSeries"] == bs
    assert "Deliv_EMA20" in core["recommendations"]["cols"]
    assert "Deliv_EMA50" in core["recommendations"]["cols"]
    assert "Deliv_Spike" in core["recommendations"]["cols"]


def test_sectors_export_and_optimize_preserves_columns(tmp_path):
    from optimize_db import optimize_database

    db_path = tmp_path / "sec.db"
    out_dir = tmp_path / "out"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE STOCK_DETAILS (
            ISIN_NUMBER TEXT, SYMBOL TEXT, COMPANY_NAME TEXT, EXCHANGE TEXT,
            LISTING_DATE TEXT, UPDATE_DATE TEXT, SECTOR TEXT, INDUSTRY TEXT, PULSE_INDEX TEXT
        )
        """
    )
    conn.executemany(
        "INSERT INTO STOCK_DETAILS VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("INE001A01018", "TCS", "TCS Ltd", "BOTH", "2004-08-25", "2026-12-01", "IT", "Information Technology", "Nifty IT"),
            ("INE001A01018", "TCS", "TCS Ltd", "BOTH", "2004-08-25", "2026-12-18", "IT", "Information Technology", "Nifty IT"),
            ("INE002A01018", "HDFCBANK", "HDFC Bank", "NSE", "1995-11-08", "2026-12-18", "Banking", "Financial Services", "Nifty Bank"),
        ],
    )
    conn.execute("CREATE TABLE STOCK_PRICES (SYMBOL TEXT, Close REAL, Date TEXT)")
    conn.execute("INSERT INTO STOCK_PRICES VALUES ('TCS', 4000.0, '2026-12-18')")
    conn.commit()
    conn.close()

    optimize_database(db_path, backup_dir=tmp_path / "backups", skip_backup=True)

    conn2 = sqlite3.connect(str(db_path))
    rows = conn2.execute("SELECT SYMBOL, SECTOR, INDUSTRY, PULSE_INDEX FROM STOCK_DETAILS ORDER BY SYMBOL").fetchall()
    conn2.close()
    assert rows == [
        ("HDFCBANK", "Banking", "Financial Services", "Nifty Bank"),
        ("TCS", "IT", "Information Technology", "Nifty IT"),
    ]

    export_web_data(db_path=db_path, out_dir=out_dir)
    import json
    core = json.loads((out_dir / "web_core.json").read_text(encoding="utf-8"))
    assert core["sectors"] == {
        "TCS": ["IT", "Nifty IT"],
        "HDFCBANK": ["Banking", "Nifty Bank"],
    }


def test_stack_yf_download_drops_phantom_nan_close_rows():
    from get_stocks_data import _stack_yf_download

    dates = pd.to_datetime(["2026-12-18", "2026-12-21"])
    cols = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits"], ["PRIVISCL.NS", "ABB.NS"]]
    )
    data = pd.DataFrame(
        [
            [3950.0, 7000.0, 4000.0, 7080.0, 3940.0, 6950.0, 3983.3, 7050.0, 10000.0, 20000.0, 0.0, 0.0, 0.0, 0.0],
            [np.nan, 7060.0, np.nan, 7120.0, np.nan, 7000.0, np.nan, 7100.0, np.nan, 21000.0, 0.0, 0.0, 0.0, 0.0],
        ],
        index=dates,
        columns=cols,
    )
    data.index.name = "Date"

    stacked = _stack_yf_download(data, ["PRIVISCL.NS", "ABB.NS"])
    priv = stacked[stacked["Ticker"] == "PRIVISCL.NS"]
    abb = stacked[stacked["Ticker"] == "ABB.NS"]
    assert len(priv) == 1
    assert priv.iloc[0]["Close"] == 3983.3
    assert len(abb) == 2
    assert abb["Close"].notna().all()


def test_fetch_stock_data_batches_retries_missing_and_stale(monkeypatch):
    import get_stocks_data as gsd

    calls = []

    def _fake_download(batch, start, **kwargs):
        calls.append({
            "batch": list(batch),
            "start": start,
            "has_end": "end" in kwargs,
            "threads": kwargs.get("threads"),
            "timeout": kwargs.get("timeout"),
        })
        if len(calls) == 1:
            # Drop CCC.NS (missing) and return only 2026-12-18 for PRIVISCL.NS (stale)
            fresh = [t for t in batch if t not in ("CCC.NS", "PRIVISCL.NS")]
            d18 = pd.to_datetime(["2026-12-18"])
            d21 = pd.to_datetime(["2026-12-18", "2026-12-21"])
            cols = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume"], fresh + ["PRIVISCL.NS"]])
            row18 = [100.0] * (len(fresh) + 1) + [102.0] * (len(fresh) + 1) + [99.0] * (len(fresh) + 1) + ([101.0] * len(fresh) + [3983.3]) + [5000.0] * (len(fresh) + 1)
            row21 = [101.0] * len(fresh) + [np.nan] + [103.0] * len(fresh) + [np.nan] + [100.0] * len(fresh) + [np.nan] + [102.0] * len(fresh) + [np.nan] + [5500.0] * len(fresh) + [np.nan]
            df = pd.DataFrame([row18, row21], index=d21, columns=cols)
            df.index.name = "Date"
            return df
        # Retry pass recovers CCC.NS and fresh 2026-12-21 bar for PRIVISCL.NS
        d21 = pd.to_datetime(["2026-12-18", "2026-12-21"])
        cols = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume"], list(batch)])
        vals18 = [100.0] * len(batch) + [102.0] * len(batch) + [99.0] * len(batch) + [3983.3 if t == "PRIVISCL.NS" else 101.0 for t in batch] + [5000.0] * len(batch)
        vals21 = [101.0] * len(batch) + [105.0] * len(batch) + [100.0] * len(batch) + [4181.0 if t == "PRIVISCL.NS" else 104.0 for t in batch] + [6000.0] * len(batch)
        df = pd.DataFrame([vals18, vals21], index=d21, columns=cols)
        df.index.name = "Date"
        return df

    class _FakeYF:
        download = staticmethod(_fake_download)

    monkeypatch.setattr(gsd, "yf", _FakeYF)
    monkeypatch.setattr(gsd, "fetch_latest_nse_bhavcopy", lambda *a, **kw: (pd.DataFrame(), None))

    tickers = [f"A{i}.NS" for i in range(20)] + ["PRIVISCL.NS", "CCC.NS"]
    out = gsd.fetch_stock_data(
        tickers,
        raw_data_needed=30,
        batch_size=30,
        pause_sec=0.0,
        threads=8,
        timeout=20,
    )
    assert len(calls) == 2
    assert calls[0]["has_end"] is False
    assert calls[0]["threads"] == 8
    assert calls[0]["timeout"] == 20
    assert calls[1]["threads"] == 4
    assert set(calls[1]["batch"]) == {"CCC.NS", "PRIVISCL.NS"}

    priv_rows = out[out["Symbol"] == "PRIVISCL"].sort_values("Date")
    assert len(priv_rows) == 2
    assert priv_rows.iloc[-1]["Close"] == 4181.0
    assert priv_rows.iloc[-1]["Date"] == pd.Timestamp("2026-12-21")

    ccc_rows = out[out["Symbol"] == "CCC"].sort_values("Date")
    assert len(ccc_rows) == 2
    assert ccc_rows.iloc[-1]["Close"] == 104.0


def test_update_current_stock_prices_monotonic_guard(tmp_path):
    import get_stocks_data as gsd

    db_path = str(tmp_path / "prices.db")
    conn = sqlite3.connect(db_path)
    pd.DataFrame([
        {"ISIN_NUMBER": "INE001A01018", "SYMBOL": "ABB", "COMPANY_NAME": "ABB India", "EXCHANGE": "BOTH", "UPDATE_DATE": "2026-12-20"},
        {"ISIN_NUMBER": "INE959A01019", "SYMBOL": "PRIVISCL", "COMPANY_NAME": "Privi Speciality", "EXCHANGE": "BOTH", "UPDATE_DATE": "2026-12-20"},
    ]).to_sql("STOCK_DETAILS", conn, index=False)
    pd.DataFrame([
        {"ISIN_NUMBER": "INE001A01018", "SYMBOL": "ABB", "EXCHANGE": "BOTH", "Date": "2026-12-21 00:00:00", "Open": 7000.0, "High": 7120.0, "Low": 6990.0, "Close": 7100.0, "Volume": 20000.0, "High_52W": 7500.0, "Pct_From_52WH": -5.33, "UPDATE_DATE": "2026-12-21"},
        {"ISIN_NUMBER": "INE959A01019", "SYMBOL": "PRIVISCL", "EXCHANGE": "BOTH", "Date": "2026-12-18 00:00:00", "Open": 3950.0, "High": 4000.0, "Low": 3940.0, "Close": 3983.3, "Volume": 12000.0, "High_52W": 4100.0, "Pct_From_52WH": -2.85, "UPDATE_DATE": "2026-12-20"},
    ]).to_sql("STOCK_PRICES", conn, index=False)
    conn.commit()
    conn.close()

    # Pass an OLDER 2026-12-18 bar for ABB (must NOT regress existing 2026-12-21 row)
    # and a NEWER 2026-12-21 bar for PRIVISCL (must update existing 2026-12-18 row)
    incoming_df = pd.DataFrame([
        {"Date": pd.Timestamp("2026-12-18"), "Symbol": "ABB", "Open": 6900.0, "High": 7000.0, "Low": 6890.0, "Close": 6950.0, "Volume": 10000.0},
        {"Date": pd.Timestamp("2026-12-21"), "Symbol": "PRIVISCL", "Open": 4000.0, "High": 4200.0, "Low": 3980.0, "Close": 4181.0, "Volume": 50000.0},
    ])

    gsd.update_current_stock_prices(db_path, incoming_df, include_delivery=False)

    conn2 = sqlite3.connect(db_path)
    res = pd.read_sql("SELECT SYMBOL, Date, Close, UPDATE_DATE FROM STOCK_PRICES ORDER BY SYMBOL", conn2).set_index("SYMBOL")
    conn2.close()
    assert str(res.loc["ABB", "Date"])[:10] == "2026-12-21"
    assert res.loc["ABB", "Close"] == 7100.0
    assert str(res.loc["ABB", "UPDATE_DATE"]) == "2026-12-21"
    assert str(res.loc["PRIVISCL", "Date"])[:10] == "2026-12-21"
    assert res.loc["PRIVISCL", "Close"] == 4181.0
    assert "T" in str(res.loc["PRIVISCL", "UPDATE_DATE"])
    assert str(res.loc["PRIVISCL", "UPDATE_DATE"]).endswith("+05:30")


def test_parse_nse_bhavcopy_csv_series_priority_and_cleaning():
    from get_stocks_data import parse_nse_bhavcopy_csv

    csv_text = "\n".join([
        "SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER",
        " RELIANCE , BE , 22-Dec-2026 , 1200, 1205, 1210, 1195, 1208, 1208.00, 1204, 1000, 12, 100, 500, 50.0",
        " RELIANCE , EQ , 22-Dec-2026 , 1235.5, 1234.6, 1237.5, 1219.2, 1235.0, 1235.00, 1227.06, 9876543, 121191, 200000, 5000000, 50.6",
        " TCS , N1 , 22-Dec-2026 , 1000, 1000, 1000, 1000, 1000, 1000.00, 1000, 100, 1, 1, 100, 100.0",
        " INFY , EQ , 22-Dec-2026 , 1115.0, 0, 1100.0, 1200.0, 1118.1, 1118.10, 1111.79, -50, 1, 10, 10, 10.0",
        " BADCLOSE , EQ , 22-Dec-2026 , 100, 100, 100, 100, 0, 0, 0, 100, 0, 0, 0, 0",
        " BADDATE , EQ , not-a-date , 100, 100, 100, 100, 100, 100, 100, 100, 0, 0, 0, 0",
        " SMALLCO , BZ , 22-Dec-2026 , 40, 41, 42, 39, 41.5, 41.50, 40.5, 12345, 5, 25, 10000, 81.0",
    ])
    parsed = parse_nse_bhavcopy_csv(csv_text.encode("utf-8"))
    expected_cols = [
        "Date", "Ticker", "Open", "High", "Low", "Close",
        "Volume", "Dividends", "Stock Splits", "Symbol",
    ]
    assert list(parsed.columns) == expected_cols
    assert set(parsed["Symbol"].tolist()) == {"RELIANCE", "INFY", "SMALLCO"}

    by_sym = parsed.set_index("Symbol")
    # EQ must beat BE for RELIANCE
    rel = by_sym.loc["RELIANCE"]
    assert rel["Ticker"] == "RELIANCE.NS"
    assert rel["Date"] == pd.Timestamp("2026-12-22")
    assert rel["Open"] == 1234.6
    assert rel["High"] == 1237.5
    assert rel["Low"] == 1219.2
    assert rel["Close"] == 1235.0
    assert rel["Volume"] == 9876543.0
    assert rel["Dividends"] == 0.0
    assert rel["Stock Splits"] == 0.0

    # INFY integrity repairs: Open=0 -> Close, High >= max(O,C), Low <= min(O,C), Volume clipped >= 0
    infy = by_sym.loc["INFY"]
    assert infy["Open"] == 1118.1
    assert infy["High"] >= 1118.1
    assert infy["Low"] <= 1118.1
    assert infy["Volume"] == 0.0


def test_fetch_stock_data_bhavcopy_overlay_skips_stale_retry(monkeypatch):
    import get_stocks_data as gsd

    calls = []

    def _fake_download(batch, start, **kwargs):
        calls.append(list(batch))
        # Simulate Yahoo having 2026-12-22 for 20 tickers, but stale 2026-12-21 for STALE1.NS
        # and a 2026-12-22 intraday bar with Dividend=2.5 for FRESH0.NS
        d21 = pd.to_datetime(["2026-12-21"])
        d22 = pd.to_datetime(["2026-12-21", "2026-12-22"])
        cols = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits"], list(batch)])
        row21 = []
        row22 = []
        for field in ["Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits"]:
            for t in batch:
                if field == "Dividends":
                    row21.append(0.0)
                    row22.append(2.5 if t == "A0.NS" else np.nan if t == "STALE1.NS" else 0.0)
                elif field == "Stock Splits":
                    row21.append(0.0)
                    row22.append(0.0 if t != "STALE1.NS" else np.nan)
                elif field == "Volume":
                    row21.append(1000.0)
                    row22.append(500.0 if t != "STALE1.NS" else np.nan)
                else:
                    row21.append(100.0)
                    row22.append(101.0 if t != "STALE1.NS" else np.nan)
        df = pd.DataFrame([row21, row22], index=d22, columns=cols)
        df.index.name = "Date"
        return df

    class _FakeYF:
        download = staticmethod(_fake_download)

    bhav_df = pd.DataFrame([
        {
            "Date": pd.Timestamp("2026-12-22"),
            "Ticker": "STALE1.NS",
            "Open": 102.0, "High": 108.0, "Low": 101.0, "Close": 107.5,
            "Volume": 99000.0, "Dividends": 0.0, "Stock Splits": 0.0, "Symbol": "STALE1",
        },
        {
            "Date": pd.Timestamp("2026-12-22"),
            "Ticker": "A0.NS",
            "Open": 102.0, "High": 106.0, "Low": 100.0, "Close": 105.0,
            "Volume": 50000.0, "Dividends": 0.0, "Stock Splits": 0.0, "Symbol": "A0",
        },
    ])

    monkeypatch.setattr(gsd, "yf", _FakeYF)
    monkeypatch.setattr(gsd, "fetch_latest_nse_bhavcopy", lambda *a, **kw: (bhav_df, "2026-12-22"))

    tickers = [f"A{i}.NS" for i in range(20)] + ["STALE1.NS"]
    out = gsd.fetch_stock_data(
        tickers,
        raw_data_needed=30,
        batch_size=30,
        pause_sec=0.0,
        threads=4,
        timeout=10,
    )
    # Only 1 Yahoo download call — stale retry for STALE1.NS must be skipped!
    assert len(calls) == 1

    s1 = out[out["Symbol"] == "STALE1"].sort_values("Date")
    assert len(s1) == 2
    assert s1.iloc[-1]["Date"] == pd.Timestamp("2026-12-22")
    assert s1.iloc[-1]["Close"] == 107.5
    assert s1.iloc[-1]["Volume"] == 99000.0
    assert pd.notna(s1.iloc[-1]["20ema"])

    # A0.NS gets Bhavcopy EOD OHLCV while preserving Yahoo's Dividend=2.5
    a0 = out[(out["Symbol"] == "A0") & (out["Date"] == pd.Timestamp("2026-12-22"))].iloc[0]
    assert a0["Close"] == 105.0
    assert a0["Volume"] == 50000.0
    assert a0["Dividends"] == 2.5


def test_export_web_data_last_updated_at_ist(tmp_path):
    import json
    from export_web_data import _get_last_updated_at_ist

    # Uses exact recorded intraday fetch time on same trading day before 15:30 IST
    assert _get_last_updated_at_ist("2026-12-23", "2026-12-23T10:19:00+05:30") == "2026-12-23T10:19:00+05:30"
    # Same day fetched at/after market close -> capped at 15:30 IST
    assert _get_last_updated_at_ist("2026-12-23", "2026-12-23T18:45:00+05:30") == "2026-12-23T15:30:00+05:30"
    # Prior trading day (e.g. overnight GH Actions run) -> always 15:30 IST of bar date
    assert _get_last_updated_at_ist("2026-12-22", "2026-12-23T01:45:00+05:30") == "2026-12-22T15:30:00+05:30"
    # Legacy plain YYYY-MM-DD -> 15:30 IST
    assert _get_last_updated_at_ist("2026-12-23", "2026-12-23") == "2026-12-23T15:30:00+05:30"
    assert _get_last_updated_at_ist(None, None) is None

    db_path = tmp_path / "lu.db"
    out_dir = tmp_path / "out"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE STOCK_PRICES (SYMBOL TEXT, Close REAL, Date TEXT, UPDATE_DATE TEXT)")
    conn.execute("INSERT INTO STOCK_PRICES VALUES ('TCS', 2533.0, '2026-12-23 00:00:00', '2026-12-23T10:19:00+05:30')")
    conn.commit()
    conn.close()

    export_web_data(db_path=db_path, out_dir=out_dir)
    core = json.loads((out_dir / "web_core.json").read_text(encoding="utf-8"))
    sigs = json.loads((out_dir / "web_signals.json").read_text(encoding="utf-8"))
    assert core["lastUpdated"] == "2026-12-23"
    assert core["lastUpdatedAt"] == "2026-12-23T10:19:00+05:30"
    assert sigs["lastUpdatedAt"] == "2026-12-23T10:19:00+05:30"
