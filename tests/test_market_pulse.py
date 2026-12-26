import datetime
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import market_pulse as mp  # noqa: E402


def test_parse_nse_index_close_csv():
    sample = (
        "Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,"
        "Closing Index Value,Points Change,Change(%),Volume,Turnover (Rs. Cr.),P/E,P/B,Div Yield\n"
        "Nifty Midcap 100,24-12-2026,60500.00,61000.50,60200.00,60868.70,300.1,0.5,123456,5000,28.1,4.2,0.8\n"
        "Nifty Smallcap 100,24-12-2026,19600.00,19800.00,19550.00,19742.80,120.0,0.6,-,2500,25.0,3.5,0.9\n"
        "Invalid Row,24-12-2026,-,-,-,-,-,-,-,-,-,-,-\n"
    )
    parsed = mp._parse_nse_index_close_csv(sample)
    assert "NIFTY MIDCAP 100" in parsed
    assert parsed["NIFTY MIDCAP 100"]["Close"] == 60868.70
    assert parsed["NIFTY MIDCAP 100"]["DateStr"] == "2026-12-24"
    assert parsed["NIFTY MIDCAP 100"]["Volume"] == 123456.0
    assert "NIFTY SMALLCAP 100" in parsed
    assert parsed["NIFTY SMALLCAP 100"]["Close"] == 19742.80
    assert parsed["NIFTY SMALLCAP 100"]["Volume"] == 0.0
    assert "INVALID ROW" not in parsed


def test_build_market_pulse_does_not_mix_tickers():
    conn = sqlite3.connect(":memory:")
    mp._ensure_tables(conn)

    start = datetime.date(2026, 6, 1)
    # 70 clean rows for Nifty 500 and Nifty Midcap 100 (primary ticker)
    rows = []
    for i in range(70):
        d = (start + datetime.timedelta(days=i)).strftime("%Y-%m-%d")
        rows.append(("^CRSLDX", "Nifty 500", "CAP_TIER", d, 20000 + i * 10, 20000 + i * 10, 20000 + i * 10, 20000 + i * 10, 0.0))
        rows.append(("NIFTY_MIDCAP_100.NS", "Nifty Midcap 100", "CAP_TIER", d, 55000 + i * 50, 55000 + i * 50, 55000 + i * 50, 55000 + i * 50, 0.0))

    # Inject 5 bogus low-scale rows from a different ticker under the same Index_Name
    for i in range(5):
        d = (start + datetime.timedelta(days=65 + i)).strftime("%Y-%m-%d")
        rows.append(("^NSEMDCP50", "Nifty Midcap 100", "CAP_TIER", d, 18000.0, 18000.0, 18000.0, 18000.0, 0.0))

    conn.executemany(
        "INSERT INTO MARKET_INDEX_HISTORY (Ticker, Index_Name, Category, Date, Open, High, Low, Close, Volume) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()

    df = mp.build_market_pulse_table(conn)
    mid = df[df["Index_Name"] == "Nifty Midcap 100"].iloc[0]
    assert mid["Ticker"] == "NIFTY_MIDCAP_100.NS"
    assert mid["Close"] > 50000
    assert mid["Ret_1W_Pct"] is not None and abs(mid["Ret_1W_Pct"]) < 10
    assert mid["Ret_1M_Pct"] is not None and mid["Ret_1M_Pct"] > 0
    assert mid["Ret_3M_Pct"] is not None and mid["Ret_3M_Pct"] > 0
    assert mid["Trend"] == "Upward"
