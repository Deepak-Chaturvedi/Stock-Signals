"""Market Pulse: Incremental NSE Index & Sectoral Relative Strength Tracker.

Maintains two SQLite tables in ``data/stocks.db``:
- ``MARKET_INDEX_HISTORY``: Daily OHLCV for broad/cap-tier/sectoral NSE indices
  (PK ``(Ticker, Date)``). Supports one-time 2021+ backfill (``--backfill``)
  and incremental 7-day daily merge on regular runs.
- ``MARKET_PULSE``: Derived summary table with 1W/1M/3M/6M returns, 50/200 EMA
  trend posture, Relative Strength vs Nifty 500, and ``Lean In`` / ``Neutral`` /
  ``Avoid`` verdicts.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
import sqlite3
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT_DIR / "data" / "stocks.db"

# (Index_Name, Category, Primary_Ticker, Fallback_Tickers, NSE_API_Name)
INDEX_UNIVERSE: List[Tuple[str, str, str, Tuple[str, ...], str]] = [
    ("Nifty 50", "BROAD", "^NSEI", (), "NIFTY 50"),
    ("Nifty 500", "CAP_TIER", "^CRSLDX", (), "NIFTY 500"),
    ("Nifty Midcap 100", "CAP_TIER", "^CNXMDCP", ("NIFTY_MIDCAP_100.NS", "^NSEMDCP50"), "NIFTY MIDCAP 100"),
    ("Nifty Smallcap 100", "CAP_TIER", "^CNXSC", ("NIFTY_SMLCAP_100.NS",), "NIFTY SMALLCAP 100"),
    ("Nifty Bank", "SECTOR", "^NSEBANK", (), "NIFTY BANK"),
    ("Nifty IT", "SECTOR", "^CNXIT", (), "NIFTY IT"),
    ("Nifty Pharma", "SECTOR", "^CNXPHARMA", (), "NIFTY PHARMA"),
    ("Nifty Auto", "SECTOR", "^CNXAUTO", (), "NIFTY AUTO"),
    ("Nifty FMCG", "SECTOR", "^CNXFMCG", (), "NIFTY FMCG"),
    ("Nifty Metal", "SECTOR", "^CNXMETAL", (), "NIFTY METAL"),
    ("Nifty Realty", "SECTOR", "^CNXREALTY", (), "NIFTY REALTY"),
    ("Nifty Energy", "SECTOR", "^CNXENERGY", (), "NIFTY ENERGY"),
    ("Nifty Infra", "SECTOR", "^CNXINFRA", (), "NIFTY INFRASTRUCTURE"),
    ("Nifty FinService", "SECTOR", "^CNXFIN", (), "NIFTY FINANCIAL SERVICES"),
    ("Nifty PSU Bank", "SECTOR", "^CNXPSUBANK", (), "NIFTY PSU BANK"),
    ("Nifty Media", "SECTOR", "^CNXMEDIA", (), "NIFTY MEDIA"),
]


def _ensure_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS MARKET_INDEX_HISTORY (
            Ticker TEXT NOT NULL,
            Index_Name TEXT NOT NULL,
            Category TEXT NOT NULL,
            Date TEXT NOT NULL,
            Open REAL,
            High REAL,
            Low REAL,
            Close REAL,
            Volume REAL,
            PRIMARY KEY (Ticker, Date)
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_mkt_hist_name_dt ON MARKET_INDEX_HISTORY (Index_Name, Date)"
    )
    conn.commit()


def _normalize_yf_frame(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        if ticker in df.columns.get_level_values(0):
            df = df[ticker].copy()
        elif ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1).copy()
        else:
            return pd.DataFrame()
    if "Close" not in df.columns:
        return pd.DataFrame()
    df = df.dropna(subset=["Close"]).copy()
    if df.empty:
        return pd.DataFrame()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.reset_index()
    dt_col = "Date" if "Date" in df.columns else df.columns[0]
    df["DateStr"] = pd.to_datetime(df[dt_col]).dt.strftime("%Y-%m-%d")
    return df


def _fetch_indices_batch(
    tickers: List[str], backfill: bool = False
) -> Dict[str, pd.DataFrame]:
    """Fetch OHLCV for a list of tickers using a single yf.download batch."""
    results: Dict[str, pd.DataFrame] = {}
    if not tickers:
        return results

    dl_kwargs = dict(
        tickers=tickers,
        interval="1d",
        group_by="ticker",
        threads=False,
        progress=False,
        auto_adjust=False,
    )
    if backfill:
        dl_kwargs["start"] = "2021-01-01"
    else:
        dl_kwargs["period"] = "7d"

    try:
        raw = yf.download(**dl_kwargs)
        for t in tickers:
            norm = _normalize_yf_frame(raw, t)
            if not norm.empty:
                results[t] = norm
    except Exception as exc:
        print(f"[market_pulse] Batch yf.download warning: {exc}")

    return results


def _upsert_index_history(
    conn: sqlite3.Connection,
    ticker: str,
    index_name: str,
    category: str,
    df: pd.DataFrame,
) -> int:
    if df.empty:
        return 0
    rows = []
    for _, r in df.iterrows():
        c_val = pd.to_numeric(r.get("Close"), errors="coerce")
        if pd.isna(c_val) or c_val <= 0:
            continue
        rows.append(
            (
                ticker,
                index_name,
                category,
                str(r["DateStr"]),
                float(r["Open"]) if pd.notna(r.get("Open")) else None,
                float(r["High"]) if pd.notna(r.get("High")) else None,
                float(r["Low"]) if pd.notna(r.get("Low")) else None,
                float(c_val),
                float(r["Volume"]) if pd.notna(r.get("Volume")) else 0.0,
            )
        )
    if not rows:
        return 0
    conn.executemany(
        """
        INSERT OR REPLACE INTO MARKET_INDEX_HISTORY
        (Ticker, Index_Name, Category, Date, Open, High, Low, Close, Volume)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def _pct_return_bars(closes: pd.Series, bars: int) -> Optional[float]:
    if len(closes) <= bars:
        return None
    cur = float(closes.iloc[-1])
    prev = float(closes.iloc[-1 - bars])
    if prev <= 0 or np.isnan(cur) or np.isnan(prev):
        return None
    return round((cur / prev - 1.0) * 100.0, 2)


def _fetch_nse_all_indices() -> Dict[str, dict]:
    """Fallback: fetch live NSE index snapshot from nseindia.com/api/allIndices."""
    url = "https://www.nseindia.com/api/allIndices"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json",
            "Referer": "https://www.nseindia.com/",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            payload = json.loads(raw.decode("utf-8"))
        out = {}
        for row in payload.get("data", []):
            nm = str(row.get("index") or "").strip().upper()
            if nm:
                out[nm] = row
        return out
    except Exception as exc:
        print(f"[market_pulse] NSE allIndices fallback warning: {exc}")
        return {}


def build_market_pulse_table(conn: sqlite3.Connection, nse_snapshot: Optional[Dict[str, dict]] = None) -> pd.DataFrame:
    """Recompute MARKET_PULSE summary table from MARKET_INDEX_HISTORY (with NSE snapshot fallback)."""
    hist = pd.read_sql_query(
        "SELECT Ticker, Index_Name, Category, Date, Close FROM MARKET_INDEX_HISTORY ORDER BY Index_Name, Date ASC",
        conn,
    )
    nse_by_name = {item[0]: item[4] for item in INDEX_UNIVERSE}
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    raw_rows = []

    if not hist.empty:
        for (idx_name, cat), grp in hist.groupby(["Index_Name", "Category"], sort=False):
            grp = grp.sort_values("Date").drop_duplicates("Date")
            closes = pd.to_numeric(grp["Close"], errors="coerce").dropna()
            if closes.empty:
                continue
            cur = float(closes.iloc[-1])
            nse_row = (nse_snapshot or {}).get(nse_by_name.get(idx_name, "").upper(), {})
            has_deep_hist = len(closes) >= 60

            if has_deep_hist:
                ema50 = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
                ema200 = float(closes.ewm(span=200, adjust=False).mean().iloc[-1])
                pct_e50 = round((cur / ema50 - 1.0) * 100.0, 2) if ema50 > 0 else 0.0
                pct_e200 = round((cur / ema200 - 1.0) * 100.0, 2) if ema200 > 0 else 0.0
                ret_1w = _pct_return_bars(closes, 5)
                ret_1m = _pct_return_bars(closes, 21)
                ret_3m = _pct_return_bars(closes, 63)
                ret_6m = _pct_return_bars(closes, 126)
                if cur > ema50 and cur > ema200:
                    trend = "Upward"
                elif cur < ema50 and cur < ema200:
                    trend = "Downward"
                else:
                    trend = "Sideways"
            else:
                # Sparse history fallback (use NSE 30d / 365d change until full backfill lands)
                r1m_nse = pd.to_numeric(nse_row.get("perChange30d"), errors="coerce")
                r1y_nse = pd.to_numeric(nse_row.get("perChange365d"), errors="coerce")
                ret_1w = _pct_return_bars(closes, 5)
                ret_1m = round(float(r1m_nse), 2) if pd.notna(r1m_nse) else _pct_return_bars(closes, 21)
                ret_3m = round(float(r1y_nse) * 0.25, 2) if pd.notna(r1y_nse) else None
                ret_6m = round(float(r1y_nse) * 0.50, 2) if pd.notna(r1y_nse) else None
                ema50 = round(cur / (1.0 + (ret_1m or 0.0) / 200.0), 2)
                ema200 = round(cur / (1.0 + (float(r1y_nse) if pd.notna(r1y_nse) else 0.0) / 200.0), 2)
                pct_e50 = round((cur / ema50 - 1.0) * 100.0, 2) if ema50 > 0 else 0.0
                pct_e200 = round((cur / ema200 - 1.0) * 100.0, 2) if ema200 > 0 else 0.0
                if (ret_1m or 0.0) > 0 and (float(r1y_nse) if pd.notna(r1y_nse) else 0.0) > 0:
                    trend = "Upward"
                elif (ret_1m or 0.0) < 0 and (float(r1y_nse) if pd.notna(r1y_nse) else 0.0) < 0:
                    trend = "Downward"
                else:
                    trend = "Sideways"

            raw_rows.append(
                {
                    "Index_Name": idx_name,
                    "Ticker": str(grp["Ticker"].iloc[-1]),
                    "Category": cat,
                    "As_Of_Date": str(grp["Date"].iloc[-1]),
                    "Close": round(cur, 2),
                    "Ret_1W_Pct": ret_1w,
                    "Ret_1M_Pct": ret_1m,
                    "Ret_3M_Pct": ret_3m,
                    "Ret_6M_Pct": ret_6m,
                    "EMA_50": round(ema50, 2),
                    "EMA_200": round(ema200, 2),
                    "Pct_Vs_EMA50": pct_e50,
                    "Pct_Vs_EMA200": pct_e200,
                    "Trend": trend,
                }
            )

    if not raw_rows:
        empty = pd.DataFrame(
            columns=[
                "Index_Name", "Ticker", "Category", "As_Of_Date", "Close",
                "Ret_1W_Pct", "Ret_1M_Pct", "Ret_3M_Pct", "Ret_6M_Pct",
                "EMA_50", "EMA_200", "Pct_Vs_EMA50", "Pct_Vs_EMA200",
                "Trend", "RS_1M_Vs_Nifty500", "RS_3M_Vs_Nifty500", "Verdict", "Updated_At",
            ]
        )
        empty.to_sql("MARKET_PULSE", conn, if_exists="replace", index=False)
        return empty

    pulse_df = pd.DataFrame(raw_rows)
    if pulse_df.empty:
        pulse_df.to_sql("MARKET_PULSE", conn, if_exists="replace", index=False)
        return pulse_df

    n500 = pulse_df[pulse_df["Index_Name"] == "Nifty 500"]
    base_1m = float(n500["Ret_1M_Pct"].iloc[0]) if not n500.empty and pd.notna(n500["Ret_1M_Pct"].iloc[0]) else 0.0
    base_3m = float(n500["Ret_3M_Pct"].iloc[0]) if not n500.empty and pd.notna(n500["Ret_3M_Pct"].iloc[0]) else 0.0

    rs1_list, rs3_list, verdicts = [], [], []
    for _, r in pulse_df.iterrows():
        rs1 = round(float(r["Ret_1M_Pct"]) - base_1m, 2) if pd.notna(r["Ret_1M_Pct"]) else 0.0
        rs3 = round(float(r["Ret_3M_Pct"]) - base_3m, 2) if pd.notna(r["Ret_3M_Pct"]) else 0.0
        rs1_list.append(rs1)
        rs3_list.append(rs3)

        trend = r["Trend"]
        if r["Index_Name"] == "Nifty 500":
            v = "Lean In" if trend == "Upward" else ("Avoid" if trend == "Downward" else "Neutral")
        else:
            if trend == "Upward" and (rs1 >= 0 or rs3 >= 0):
                v = "Lean In"
            elif trend == "Downward" and (rs1 < 0 or rs3 < 0):
                v = "Avoid"
            else:
                v = "Neutral"
        verdicts.append(v)

    pulse_df["RS_1M_Vs_Nifty500"] = rs1_list
    pulse_df["RS_3M_Vs_Nifty500"] = rs3_list
    pulse_df["Verdict"] = verdicts
    pulse_df["Updated_At"] = now_str

    cat_order = {"BROAD": 0, "CAP_TIER": 1, "SECTOR": 2}
    pulse_df["_cat_ord"] = pulse_df["Category"].map(lambda c: cat_order.get(c, 9))
    pulse_df = pulse_df.sort_values(
        ["_cat_ord", "RS_3M_Vs_Nifty500"], ascending=[True, False]
    ).drop(columns=["_cat_ord"]).reset_index(drop=True)

    pulse_df.to_sql("MARKET_PULSE", conn, if_exists="replace", index=False)
    return pulse_df


def update_market_pulse(db_path: Path | str = DEFAULT_DB_PATH, backfill: bool = False) -> pd.DataFrame:
    """Fetch index OHLCV (backfill 2021+ or 7d incremental merge) and rebuild MARKET_PULSE."""
    conn = sqlite3.connect(str(db_path))
    try:
        _ensure_tables(conn)
        cnt = conn.execute("SELECT COUNT(*) FROM MARKET_INDEX_HISTORY").fetchone()[0]
        do_backfill = backfill or (cnt < 100)

        primary_tickers = [item[2] for item in INDEX_UNIVERSE]
        fetched = _fetch_indices_batch(primary_tickers, backfill=do_backfill)

        total_upserted = 0
        missing_items = []
        for idx_name, cat, primary, alts, nse_name in INDEX_UNIVERSE:
            df = fetched.get(primary)
            if df is not None and not df.empty:
                total_upserted += _upsert_index_history(conn, primary, idx_name, cat, df)
            else:
                missing_items.append((idx_name, cat, primary, alts, nse_name))

        # Retry alternate tickers in one batch if any primary ticker was missing
        still_missing = []
        if missing_items:
            alt_tickers = [alt for _, _, _, alts, _ in missing_items for alt in alts]
            alt_fetched = _fetch_indices_batch(alt_tickers, backfill=do_backfill) if alt_tickers else {}
            for idx_name, cat, primary, alts, nse_name in missing_items:
                found = False
                for alt in alts:
                    df = alt_fetched.get(alt)
                    if df is not None and not df.empty:
                        total_upserted += _upsert_index_history(conn, alt, idx_name, cat, df)
                        found = True
                        break
                if not found:
                    still_missing.append((idx_name, cat, primary, nse_name))

        # NSE allIndices fallback when Yahoo Finance is rate-limited
        nse_snapshot = _fetch_nse_all_indices() if (still_missing or cnt < 100) else None
        if still_missing and nse_snapshot:
            today_str = datetime.date.today().strftime("%Y-%m-%d")
            for idx_name, cat, primary, nse_name in still_missing:
                row = nse_snapshot.get(nse_name.upper())
                if not row or not row.get("last"):
                    continue
                df_one = pd.DataFrame([{
                    "DateStr": today_str,
                    "Open": row.get("open"),
                    "High": row.get("high"),
                    "Low": row.get("low"),
                    "Close": row.get("last"),
                    "Volume": 0.0,
                }])
                total_upserted += _upsert_index_history(conn, primary, idx_name, cat, df_one)

        pulse_df = build_market_pulse_table(conn, nse_snapshot=nse_snapshot)
        print(
            f"[market_pulse] {'Backfill' if do_backfill else '7d incremental'}: "
            f"upserted {total_upserted} rows | MARKET_PULSE={len(pulse_df)} indices"
        )
        return pulse_df
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Update MARKET_INDEX_HISTORY and MARKET_PULSE.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to SQLite DB")
    parser.add_argument("--backfill", action="store_true", help="Run full 2021+ historical backfill")
    args = parser.parse_args()
    df_out = update_market_pulse(args.db, backfill=args.backfill)
    if not df_out.empty:
        print(df_out[["Index_Name", "Category", "As_Of_Date", "Close", "Ret_1M_Pct", "Ret_3M_Pct", "Trend", "RS_3M_Vs_Nifty500", "Verdict"]].to_string(index=False))
