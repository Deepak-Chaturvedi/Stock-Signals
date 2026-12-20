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
