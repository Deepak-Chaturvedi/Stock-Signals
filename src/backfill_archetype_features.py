"""One-time local backfill of v1.4.1 live technicals & signal-day structural features.

Reads cached OHLCV batches from ``data/backups/backfill_cache/batch_*.pkl``
(zero Yahoo Finance API calls) and populates:
1. ``STOCK_PRICES``: live EMAs, 52W High, VCR, Wilder RSIs, A/D, CMF_60, UD_Vol_50, Eff_20,
   and optional NSE MTO Delivery_Pct.
2. ``SIGNAL_RETURNS``: signal-day structural columns for 2022+ rows so the
   recommendation engine trains directly on them.
"""

from __future__ import annotations

import glob
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from get_stocks_data import compute_technical_features, fetch_latest_nse_delivery_pct

DB_PATH = ROOT_DIR / "data" / "stocks.db"
CACHE_GLOB = str(ROOT_DIR / "data" / "backups" / "backfill_cache" / "batch_*.pkl")

LIVE_TECH_COLS = [
    "20ema", "50ema", "100ema", "200ema", "30dv", "7dv",
    "EMA200_Slope_20d", "Stage2_Trend", "High_52W", "Pct_From_52WH",
    "VCR_10_50", "Prior_12M_Ret", "RSI_14", "RSI_21", "RSI_21_EMA",
    "RSI_50", "RSI_50_EMA", "RSI21_Cool", "AD_Above_EMA50",
    "AD_Rising_20d", "AD_OK", "CMF_60", "UD_Vol_50", "Eff_20",
]

STRUCTURAL_COLS = [
    "Stage2_Trend", "Pct_From_52WH", "VCR_10_50", "Prior_12M_Ret",
    "AD_OK", "CMF_60", "UD_Vol_50", "Eff_20", "RSI21_Cool",
]


def backfill_from_local_cache(
    db_path: Path = DB_PATH,
    cache_glob: str = CACHE_GLOB,
    try_nse_delivery: bool = True,
) -> dict:
    batch_files = sorted(glob.glob(cache_glob))
    if not batch_files:
        raise FileNotFoundError(f"No backfill cache files found at {cache_glob}")

    conn = sqlite3.connect(str(db_path))
    try:
        sr_df = pd.read_sql_query("SELECT * FROM SIGNAL_RETURNS", conn)
        sp_df = pd.read_sql_query("SELECT * FROM STOCK_PRICES", conn)

        # Target (Symbol, Signal_date) keys we want to enrich in SIGNAL_RETURNS
        sr_keys = set(
            zip(
                sr_df["Symbol"].astype(str).str.strip().str.upper(),
                pd.to_datetime(sr_df["Signal_date"], errors="coerce").dt.strftime("%Y-%m-%d"),
            )
        )

        live_rows = {}
        sig_rows = {}

        for idx, bf in enumerate(batch_files, start=1):
            raw = pd.read_pickle(bf)
            if raw is None or raw.empty:
                continue
            df = raw.copy()
            if "Ticker" not in df.columns and "Symbol" in df.columns:
                df["Ticker"] = df["Symbol"]
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date", "Close"])
            if df.empty:
                continue

            feat = compute_technical_features(df)
            feat["_sym"] = feat["Ticker"].astype(str).str.replace(".NS", "", regex=False).str.strip().str.upper()
            feat["_dt"] = feat["Date"].dt.strftime("%Y-%m-%d")

            # Latest row per symbol for STOCK_PRICES live technicals
            latest_g = feat.sort_values("Date").groupby("_sym", as_index=False).last()
            for _, r in latest_g.iterrows():
                sym = r["_sym"]
                prev = live_rows.get(sym)
                if prev is None or str(r["_dt"]) >= str(prev["_dt"]):
                    d = {"_dt": r["_dt"]}
                    for c in LIVE_TECH_COLS:
                        val = r.get(c)
                        d[c] = None if pd.isna(val) else float(val)
                    live_rows[sym] = d

            # Signal-day structural features for SIGNAL_RETURNS (vectorized key check)
            mask = [k in sr_keys for k in zip(feat["_sym"], feat["_dt"])]
            feat_idx = feat[mask]
            for _, r in feat_idx.iterrows():
                key = (r["_sym"], r["_dt"])
                d = {}
                for c in STRUCTURAL_COLS:
                    val = r.get(c)
                    d[c] = None if pd.isna(val) else float(val)
                sig_rows[key] = d
            if idx % 10 == 0 or idx == len(batch_files):
                print(f"Processed batch {idx}/{len(batch_files)}...", flush=True)

        # 1. Update STOCK_PRICES preserving existing price/date columns
        sp_df["_sym"] = sp_df["SYMBOL"].astype(str).str.strip().str.upper()
        for col in LIVE_TECH_COLS:
            sp_df[col] = sp_df["_sym"].map(lambda s: live_rows.get(s, {}).get(col))

        deliv_map = fetch_latest_nse_delivery_pct() if try_nse_delivery else {}
        if deliv_map:
            sp_df["Delivery_Pct"] = sp_df["_sym"].map(deliv_map)
        elif "Delivery_Pct" not in sp_df.columns:
            sp_df["Delivery_Pct"] = np.nan

        sp_out = sp_df.drop(columns=["_sym"])
        sp_out.to_sql("STOCK_PRICES", conn, if_exists="replace", index=False)

        # 2. Update SIGNAL_RETURNS preserving all existing columns & rows
        sr_syms = sr_df["Symbol"].astype(str).str.strip().str.upper()
        sr_dts = pd.to_datetime(sr_df["Signal_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        sr_pair = list(zip(sr_syms, sr_dts))
        for col in STRUCTURAL_COLS:
            sr_df[col] = [sig_rows.get(k, {}).get(col) for k in sr_pair]

        sr_df = sr_df.where(pd.notnull(sr_df), None)
        sr_df.to_sql("SIGNAL_RETURNS", conn, if_exists="replace", index=False)
        conn.commit()

        sp_cov = round(float(sp_out["Stage2_Trend"].notna().mean() * 100.0), 1)
        sr_2022 = sr_df[sr_df["Signal_date"].astype(str) >= "2022-01-01"]
        sr_cov = round(float(pd.Series(sr_2022["Stage2_Trend"]).notna().mean() * 100.0), 1) if len(sr_2022) else 0.0

        summary = {
            "batches": len(batch_files),
            "stock_prices_total": len(sp_out),
            "stock_prices_cov_pct": sp_cov,
            "delivery_pct_count": int(sp_out["Delivery_Pct"].notna().sum()),
            "signal_returns_2022_plus": len(sr_2022),
            "signal_returns_cov_pct": sr_cov,
        }
        print(f"Backfill complete: {summary}")
        return summary
    finally:
        conn.close()


if __name__ == "__main__":
    backfill_from_local_cache()
