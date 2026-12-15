"""
src/backfill_historical_signals.py
One-time, resumable historical backfill (2022-01-01 onwards) using OHLCV from 2021-01-01.
Preserves all existing signals in SIGNAL_ACCUMULATION_STEADY, SIGNAL_EMA_CROSS, and SIGNAL_RETURNS.
"""
import datetime
import os
import shutil
import sqlite3
import time

import numpy as np
import pandas as pd
import yfinance as yf

from accumulation_signal import (
    detect_gradual_accumulation_historical,
    filter_accumulation,
    save_accumulation_to_db,
)
from ema_signal import (
    calculate_ad,
    calculate_cmo,
    clean_signal_columns,
    get_ema_signal,
    save_EMA_signal_to_db,
)
from get_stocks_data import update_current_stock_prices
from recommendation_engine import generate_recommendations
from signal_returns import generate_signal_returns


def _backup_db(db_path):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    backup_dir = os.path.join(base_dir, "data", "backups")
    os.makedirs(backup_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d")
    backup_path = os.path.join(backup_dir, f"stocks_pre_backfill_{stamp}.db")
    if not os.path.exists(backup_path):
        shutil.copy2(db_path, backup_path)
        print(f"💾 Backup created: {backup_path}")
    else:
        print(f"💾 Using existing today's backup: {backup_path}")
    return backup_path


def _download_ohlcv_resumable(tickers, start_ohlcv, batch_size, pause_sec, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    end_dt = pd.Timestamp.today().strftime("%Y-%m-%d")
    chunk_frames = []
    total_batches = (len(tickers) + batch_size - 1) // batch_size

    for b_idx in range(total_batches):
        batch = tickers[b_idx * batch_size : (b_idx + 1) * batch_size]
        cache_file = os.path.join(cache_dir, f"batch_{b_idx:03d}.pkl")
        if os.path.exists(cache_file):
            df_chunk = pd.read_pickle(cache_file)
            if not df_chunk.empty:
                chunk_frames.append(df_chunk)
            continue

        print(f"⬇️ Batch {b_idx + 1}/{total_batches} ({len(batch)} tickers)...")
        data = pd.DataFrame()
        for attempt in range(3):
            try:
                data = yf.download(
                    batch,
                    start=start_ohlcv,
                    end=end_dt,
                    threads=True,
                    interval="1d",
                    auto_adjust=True,
                    actions=True,
                    progress=False,
                )
                if not data.empty:
                    break
            except Exception as e:
                print(f"⚠️ Batch {b_idx + 1} attempt {attempt + 1} error: {e}")
            time.sleep(pause_sec * (attempt + 1))

        if data.empty:
            print(f"⚠️ Batch {b_idx + 1} returned empty — skipping for now (re-run to retry).")
            continue

        if isinstance(data.columns, pd.MultiIndex):
            df_chunk = (
                data.stack()
                .reset_index()
                .rename(columns={"level_1": "Ticker"})
                .sort_values(["Ticker", "Date"])
            )
        else:
            df_chunk = data.reset_index()
            df_chunk["Ticker"] = batch[0]

        df_chunk.to_pickle(cache_file)
        chunk_frames.append(df_chunk)
        time.sleep(pause_sec)

    if not chunk_frames:
        return pd.DataFrame()

    df = pd.concat(chunk_frames, ignore_index=True)
    df.sort_values(["Ticker", "Date"], inplace=True)
    df["20ema"] = df.groupby("Ticker")["Close"].transform(lambda x: x.ewm(span=20, adjust=False).mean())
    df["50ema"] = df.groupby("Ticker")["Close"].transform(lambda x: x.ewm(span=50, adjust=False).mean())
    df["100ema"] = df.groupby("Ticker")["Close"].transform(lambda x: x.ewm(span=100, adjust=False).mean())
    df["200ema"] = df.groupby("Ticker")["Close"].transform(lambda x: x.ewm(span=200, adjust=False).mean())
    df["30dv"] = df.groupby("Ticker")["Volume"].transform(lambda x: x.rolling(window=30).mean())
    df["7dv"] = df.groupby("Ticker")["Volume"].transform(lambda x: x.rolling(window=7).mean())
    df["Symbol"] = df["Ticker"].astype(str).str.replace(".NS", "", regex=False)
    df.reset_index(drop=True, inplace=True)
    print(f"📊 Combined OHLCV: {len(df):,} rows ({df['Date'].min()} -> {df['Date'].max()})")
    return df


def _build_historical_ema_df(stock_df, start_signals):
    end_dt = pd.Timestamp.today().strftime("%Y-%m-%d")
    golden_cross = get_ema_signal(
        stock_df, start_signals, end_dt, "50ema", "200ema", "Golden cross", "Death cross", vol_thresh=1.5
    )
    if golden_cross.empty:
        return pd.DataFrame()

    cmo_df = calculate_cmo(stock_df)
    ad_df = calculate_ad(stock_df)

    gc = golden_cross.merge(cmo_df[["Ticker", "Date", "CMO"]], on=["Ticker", "Date"], how="left")
    gc = gc.merge(ad_df, on=["Date", "Symbol"], how="left")

    # Compute 52-week low proximity directly from OHLCV (no per-ticker .info calls)
    ohlcv_52w = stock_df[["Symbol", "Date", "Close", "Low"]].copy()
    ohlcv_52w["low_52w"] = ohlcv_52w.groupby("Symbol")["Low"].transform(
        lambda x: x.rolling(252, min_periods=60).min()
    )
    ohlcv_52w["upFrom52wlow"] = (ohlcv_52w["Close"] - ohlcv_52w["low_52w"]) / ohlcv_52w["low_52w"].replace(0, np.nan)
    gc = gc.merge(ohlcv_52w[["Symbol", "Date", "upFrom52wlow"]], on=["Symbol", "Date"], how="left")

    gc["Date_2"] = pd.to_datetime(gc["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = pd.DataFrame({
        "Symbol": gc["Symbol"],
        "signal_1": "",
        "Date_1": "",
        "Price_1": np.nan,
        "7dratio_1": np.nan,
        "30dratio_1": np.nan,
        "Vol1": np.nan,
        "Mom1": np.nan,
        "signal_2": gc["signal"],
        "Date_2": gc["Date_2"],
        "Price_2": gc["Price"],
        "7dratio_2": gc["7dratio"],
        "30dratio_2": gc["30dratio"],
        "Vol2": gc["volume_change"],
        "Mom2": gc["CMO"],
        "AD": gc.get("AD"),
        "AD_50": gc.get("AD_50"),
        "upFrom52wlow": gc.get("upFrom52wlow"),
        # Older stamp so existing live records always win on duplicate keys
        "update date": "1900-01-01",
    })
    return clean_signal_columns(out)


def _print_year_counts(conn, label):
    print(f"\n--- {label} ---")
    for tbl, col in [
        ("SIGNAL_ACCUMULATION_STEADY", "Date"),
        ("SIGNAL_EMA_CROSS", "Date_2"),
        ("SIGNAL_RETURNS", "Signal_date"),
    ]:
        try:
            rows = conn.execute(
                f"SELECT strftime('%Y', {col}) AS yr, count(*) FROM {tbl} WHERE {col} IS NOT NULL GROUP BY yr ORDER BY yr"
            ).fetchall()
            print(f"  {tbl}: {dict(rows)}")
        except Exception as e:
            print(f"  {tbl}: error ({e})")


def run_historical_backfill(
    db_path,
    start_ohlcv="2021-01-01",
    start_signals="2022-01-01",
    batch_size=50,
    pause_sec=3.0,
    cache_dir=None,
):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if cache_dir is None:
        cache_dir = os.path.join(base_dir, "data", "backups", "backfill_cache")

    _backup_db(db_path)

    conn = sqlite3.connect(db_path)
    _print_year_counts(conn, "BEFORE BACKFILL")
    tickers_df = pd.read_sql_query(
        "SELECT DISTINCT SYMBOL FROM STOCK_DETAILS WHERE UPPER(TRIM(EXCHANGE)) IN ('NSE', 'BOTH') "
        "AND UPDATE_DATE = (SELECT MAX(UPDATE_DATE) FROM STOCK_DETAILS)",
        conn,
    )
    conn.close()

    tickers = [f"{s.strip().upper()}.NS" for s in tickers_df["SYMBOL"].dropna().tolist() if s.strip()]
    print(f"🎯 Universe: {len(tickers)} NSE/BOTH tickers (OHLCV from {start_ohlcv}, signals from {start_signals})")

    stock_df = _download_ohlcv_resumable(tickers, start_ohlcv, batch_size, pause_sec, cache_dir)
    if stock_df.empty:
        raise RuntimeError("No OHLCV data downloaded. Check network/rate limits and re-run to resume.")

    # 1. Update STOCK_PRICES with latest Close
    update_current_stock_prices(db_path, stock_df)

    # 2. Historical Accumulation (non-destructive merge)
    acc_hist = detect_gradual_accumulation_historical(stock_df, start_date=start_signals, cooldown_days=20)
    acc_filtered = filter_accumulation(acc_hist)
    print(f"📈 Historical Accumulation signals detected: {len(acc_filtered)}")
    save_accumulation_to_db(acc_filtered, db_path)

    # 3. Historical EMA Crossovers (non-destructive merge)
    ema_hist = _build_historical_ema_df(stock_df, start_signals)
    print(f"📈 Historical EMA Crossovers detected: {len(ema_hist)}")
    if not ema_hist.empty:
        save_EMA_signal_to_db(ema_hist, db_path)

    # 4. Recompute / Upsert SIGNAL_RETURNS + Recommendations + VACUUM
    generate_signal_returns(db_path, stock_df)
    generate_recommendations(db_path)

    conn = sqlite3.connect(db_path)
    _print_year_counts(conn, "AFTER BACKFILL")
    conn.execute("VACUUM")
    conn.close()
    print("✅ Historical backfill & VACUUM complete.")
