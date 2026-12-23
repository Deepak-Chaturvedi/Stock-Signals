# ============================================================
# src/ema_signal.py
# ============================================================
import pandas as pd
import numpy as np
import datetime
import time
import yfinance as yf
import sqlite3
import pandas as pd

# ============================================================
# EMA SIGNAL GENERATION
# ============================================================
def get_ema_signal(data, start_dt, end_dt, ema1, ema2, HighSignal, LowSignal, vol_thresh=1.5):
    """Detect EMA crossovers (Golden/Death) with volume filters."""
    mask_period = (data["Date"] >= start_dt) & (data["Date"] <= end_dt)
    df = data.loc[mask_period].copy()

    # Find tickers with both conditions (ema1>ema2 and ema1<ema2 in period)
    df_gc1 = df.loc[df[ema1] > df[ema2], "Ticker"].unique()
    df_gc2 = df.loc[df[ema1] < df[ema2], "Ticker"].unique()
    cross_tickers = np.intersect1d(df_gc1, df_gc2)

    signals = []

    for ticker in cross_tickers:
        stock = df[df["Ticker"] == ticker].reset_index(drop=True)
        cross_high = stock[stock[ema1] > stock[ema2]].index
        cross_low = stock[stock[ema1] < stock[ema2]].index

        for i in range(1, len(stock)):
            if (i - 1 in cross_low) and (i in cross_high):
                signals.append([ticker, HighSignal, stock.loc[i, "Date"], stock.loc[i, "Close"],
                                stock.loc[i, "Volume"], stock.loc[i, "7dv"], stock.loc[i, "30dv"]])
            elif (i - 1 in cross_high) and (i in cross_low):
                signals.append([ticker, LowSignal, stock.loc[i, "Date"], stock.loc[i, "Close"],
                                stock.loc[i, "Volume"], stock.loc[i, "7dv"], stock.loc[i, "30dv"]])

    if not signals:
        print("No crossovers found.")
        return pd.DataFrame()

    signal_df = pd.DataFrame(signals, columns=["Ticker", "signal", "Date", "Price", "Volume", "7dAvgVol", "30dAvgVol"])
    signal_df["Symbol"] = signal_df["Ticker"].str.replace(".NS", "", regex=False)

    # Volume filters
    signal_df["7dratio"] = signal_df["Volume"] / signal_df["7dAvgVol"]
    signal_df["30dratio"] = signal_df["7dAvgVol"] / signal_df["30dAvgVol"]
    signal_df["volume_change"] = signal_df[["7dratio", "30dratio"]].max(axis=1)
    signal_df = signal_df[signal_df["30dAvgVol"] >= 1000]
    signal_df = signal_df[signal_df["volume_change"] > vol_thresh]
    signal_df = signal_df[signal_df["Price"] > 10]

    signal_df.sort_values(by=["Date", "volume_change"], ascending=False, inplace=True)
    print(f"{signal_df.Ticker.nunique()} tickers with {ema1}/{ema2} crossover between {start_dt}–{end_dt}")

    return signal_df


# ============================================================
# CHANDE MOMENTUM OSCILLATOR (CMO)
# ============================================================
def calculate_cmo(df, period=50, price_var="Close"):
    """Compute Chande Momentum Oscillator and 7-day smoothed CMO."""
    df = df.copy()
    df["Change"] = df[price_var].diff()
    df["Gain"] = df["Change"].clip(lower=0)
    df["Loss"] = -df["Change"].clip(upper=0)
    df["Sum_Gain"] = df["Gain"].rolling(window=period).sum()
    df["Sum_Loss"] = df["Loss"].rolling(window=period).sum()
    df["CMO"] = 100 * (df["Sum_Gain"] - df["Sum_Loss"]) / (df["Sum_Gain"] + df["Sum_Loss"])
    df["7dCMO"] = df.groupby("Ticker")["CMO"].transform(lambda x: x.ewm(span=7, adjust=False).mean())
    return df.drop(columns=["Change", "Gain", "Loss", "Sum_Gain", "Sum_Loss"])


# ============================================================
# ACCUMULATION / DISTRIBUTION (AD)
# ============================================================
def calculate_ad(df):
    """Calculate AD and normalized 50-day AD."""
    df = df.copy()
    df["AD_raw"] = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / (df["High"] - df["Low"]) * df["Volume"]
    df["AD"] = (df["AD_raw"] / df["Volume"]).round(2)
    df["AD_50"] = df.groupby("Ticker")["AD_raw"].transform(lambda x: x.rolling(50, min_periods=1).sum())
    df["AD_50"] = (df["AD_50"] / df.groupby("Ticker")["AD_50"].transform(lambda x: x.abs().max())).round(2)
    df["Symbol"] = df["Ticker"].str.replace(".NS", "", regex=False)
    return df[["Date", "Symbol", "AD", "AD_50"]]


# ============================================================
# STOCK METADATA FETCHER
# ============================================================
import pandas as pd
import yfinance as yf
import time
import random
from pathlib import Path

def get_stock_metadata(symbols, sleep_time=1.5, max_retries=3, cache_path=None):
    """
    Fetch stock metadata from Yahoo Finance with retry, error handling, and optional caching.

    Parameters
    ----------
    symbols : list
        List of stock symbols (without .NS suffix)
    sleep_time : int, optional
        Delay between API calls to avoid rate limits (default 2s)
    max_retries : int, optional
        Number of times to retry a failed fetch
    cache_path : str or Path, optional
        Path to a CSV cache file; if provided, previously fetched symbols will be reused

    Returns
    -------
    pd.DataFrame
        Cleaned metadata for available symbols
    """

    fields = [
        "symbol", "currentPrice", "marketCap", "52WeekChange", "debtToEquity", "priceToBook",
        "trailingPE", "fiftyTwoWeekLow", "fiftyTwoWeekHigh", "trailingEps",
        "priceToSalesTrailing12Months", "totalCashPerShare", "beta"
    ]

    # ✅ Step 1: Load cache if provided
    cache_df = pd.DataFrame()
    if cache_path and Path(cache_path).exists():
        cache_df = pd.read_csv(cache_path)
        cached_symbols = set(cache_df["SYMBOL"].unique())
        symbols = [s for s in symbols if s not in cached_symbols]
        print(f"♻️ Using cached data for {len(cached_symbols)} symbols, fetching {len(symbols)} new.")
    else:
        cached_symbols = set()

    stock_data = []

    # ✅ Step 2: Fetch metadata with retry logic
    for sym in symbols:
        full_sym = sym + ".NS"
        attempt = 0
        success = False
        info = {}

        while attempt < max_retries and not success:
            try:
                info = yf.Ticker(full_sym).info or {}
                record = {field: info.get(field) for field in fields}
                record["symbol"] = full_sym  # Always include
                stock_data.append(record)
                success = True
                time.sleep(sleep_time + random.uniform(0.3, 1.2))  # Random delay
            except Exception as e:
                attempt += 1
                wait = sleep_time * (2 ** attempt)
                print(f"⚠️ Error fetching {sym} (attempt {attempt}/{max_retries}): {e}")
                time.sleep(wait)

        if not success:
            print(f"❌ Failed to fetch {sym} after {max_retries} retries.")

    # ✅ Step 3: Build DataFrame
    df_meta = pd.DataFrame(stock_data).drop_duplicates(subset=["symbol"], keep="last")

    if df_meta.empty and cache_df.empty:
        print("⚠️ No metadata fetched. Check your internet connection or Yahoo Finance rate limit.")
        return pd.DataFrame()

    # ✅ Step 4: Derive calculated fields
    df_meta["SYMBOL"] = df_meta["symbol"].str.replace(".NS", "", regex=False)
    df_meta["update_date"] = pd.Timestamp.today().strftime("%Y-%m-%d")

    # Fill numeric NaNs safely
    num_cols = df_meta.select_dtypes(include=["number"]).columns
    df_meta[num_cols] = df_meta[num_cols].fillna(0)

    # Derived metrics
    df_meta["MCapCrore"] = (df_meta["marketCap"] / 1e7).round(2)
    df_meta["debtToEquity"] = df_meta["debtToEquity"] / 100
    df_meta["upFrom52wlow"] = (df_meta["currentPrice"] - df_meta["fiftyTwoWeekLow"]) / (
        (df_meta["fiftyTwoWeekHigh"] - df_meta["fiftyTwoWeekLow"]).replace(0, pd.NA)
    )

    bins = [-float("inf"), 500, 1000, 5000, 20000, float("inf")]
    labels = ["Nano Cap", "Micro Cap", "Small Cap", "Mid Cap", "Large Cap"]
    df_meta["Capitalization"] = pd.cut(df_meta["MCapCrore"], bins=bins, labels=labels)

    df_meta["PricetoCash"] = df_meta["currentPrice"] / df_meta["totalCashPerShare"].replace(0, pd.NA)

    # ✅ Step 5: Merge cache (if used)
    if not cache_df.empty:
        df_meta = pd.concat([cache_df, df_meta], ignore_index=True).drop_duplicates(
            subset=["SYMBOL"], keep="last"
        )

    # ✅ Step 6: Save cache
    if cache_path:
        df_meta.to_csv(cache_path, index=False)
        print(f"💾 Cached metadata saved to {cache_path}")

    print(f"✅ Metadata fetched for {len(df_meta)} total stocks")
    return df_meta



# ============================================================
# FINAL WRAPPER FUNCTION
# ============================================================
def _compute_live_price_snapshot(df, symbols):
    """Compute live currentPrice and upFrom52wlow directly from stock_df."""
    sym_set = {str(s).strip().upper() for s in symbols if str(s).strip()}
    if not sym_set or df is None or df.empty:
        return pd.DataFrame(columns=["SYMBOL", "currentPrice", "upFrom52wlow"])

    sub = df.copy()
    if "Symbol" not in sub.columns:
        sub["Symbol"] = sub["Ticker"].astype(str).str.replace(".NS", "", regex=False)
    sub["_sym"] = sub["Symbol"].astype(str).str.strip().str.upper()
    sub = sub[sub["_sym"].isin(sym_set)].copy()
    if sub.empty:
        return pd.DataFrame(columns=["SYMBOL", "currentPrice", "upFrom52wlow"])

    sub["Close"] = pd.to_numeric(sub["Close"], errors="coerce")
    sub = sub[sub["Close"].notna() & (sub["Close"] > 0)].sort_values("Date")
    if sub.empty:
        return pd.DataFrame(columns=["SYMBOL", "currentPrice", "upFrom52wlow"])

    rows = []
    for sym, grp in sub.groupby("_sym"):
        tail = grp.tail(252)
        cur_p = float(tail["Close"].iloc[-1])
        low_col = pd.to_numeric(tail["Low"], errors="coerce") if "Low" in tail.columns else tail["Close"]
        high_col = pd.to_numeric(tail["High"], errors="coerce") if "High" in tail.columns else tail["Close"]
        low_52w = float(low_col.min()) if low_col.notna().any() else cur_p
        high_52w = float(high_col.max()) if high_col.notna().any() else cur_p
        span = high_52w - low_52w
        up_from_low = (cur_p - low_52w) / span if span > 0 else np.nan
        rows.append({
            "SYMBOL": sym,
            "currentPrice": cur_p,
            "upFrom52wlow": up_from_low,
        })
    return pd.DataFrame(rows)


def generate_ema_signals(df, analysis_period=30, vol_thresh=1.5, output_period=30, db_path=None):
    """
    Full EMA signal generation pipeline.
    When db_path is provided, reads cached monthly fundamentals from STOCK_DETAILS
    (fetching only missing symbols) and computes live currentPrice / upFrom52wlow
    from df. Returns: long_stocks, short_stocks, ema_df_final
    """
    start_dt = (datetime.datetime.today() - datetime.timedelta(days=analysis_period)).strftime("%Y-%m-%d")
    end_dt = pd.Timestamp.today().strftime("%Y-%m-%d")

    # --- Step 1: Get signals ---
    price_cross = get_ema_signal(df, start_dt, end_dt, "Close", "200ema", "Price_gt_200ema", "Price_lt_200ema", 2)
    golden_cross = get_ema_signal(df, start_dt, end_dt, "50ema", "200ema", "Golden cross", "Death cross", vol_thresh)

    if price_cross.empty and golden_cross.empty:
        empty = pd.DataFrame()
        return empty, empty, empty

    # Ensure expected columns exist if one side is empty
    sig_cols = ["Ticker", "signal", "Date", "Price", "Volume", "7dAvgVol", "30dAvgVol", "Symbol", "7dratio", "30dratio", "volume_change"]
    if price_cross.empty:
        price_cross = pd.DataFrame(columns=sig_cols)
    if golden_cross.empty:
        golden_cross = pd.DataFrame(columns=sig_cols)

    # --- Step 2: Momentum + AD (pre-filtered to crossover tickers only) ---
    cross_tickers = set()
    if not price_cross.empty:
        cross_tickers.update(price_cross["Ticker"].dropna().unique().tolist())
    if not golden_cross.empty:
        cross_tickers.update(golden_cross["Ticker"].dropna().unique().tolist())
    sub_df = df[df["Ticker"].isin(cross_tickers)].copy() if cross_tickers else df

    cmo_df = calculate_cmo(sub_df)
    ad_df = calculate_ad(sub_df)

    # Add Chande Momentum Oscillator (CMO) to signals
    price_cross = price_cross.merge(cmo_df[["Ticker", "Date", "CMO"]], on=["Ticker", "Date"], how="left")
    golden_cross = golden_cross.merge(cmo_df[["Ticker", "Date", "CMO"]], on=["Ticker", "Date"], how="left")

    ema_signal = pd.merge(price_cross, golden_cross, on="Symbol", how="outer", suffixes=("_1", "_2"))
    ema_signal = ema_signal.merge(ad_df, left_on=["Date_2", "Symbol"], right_on=["Date", "Symbol"], how="left")
    if "Date" in ema_signal.columns:
        ema_signal.drop(columns=["Date"], inplace=True)

    # --- Step 3: Metadata (STOCK_DETAILS monthly cache when db_path is provided) ---
    sig_symbols = ema_signal["Symbol"].dropna().unique().tolist()
    if db_path and str(db_path).strip():
        try:
            from refresh_stock_fundamentals import refresh_missing_fundamentals
        except ImportError:
            from src.refresh_stock_fundamentals import refresh_missing_fundamentals

        fund_df = refresh_missing_fundamentals(db_path, sig_symbols)
        live_df = _compute_live_price_snapshot(sub_df, sig_symbols)
        if fund_df.empty:
            meta_df = live_df.copy()
            for col in ("MCap", "Capitalization", "PE", "PB", "EPS", "PS", "debtToEquity", "CashperShare", "beta", "META_UPDATED_DATE"):
                meta_df[col] = np.nan
        else:
            meta_df = pd.merge(live_df, fund_df, on="SYMBOL", how="outer")

        today_str = pd.Timestamp.today().strftime("%Y-%m-%d")
        meta_df["MCapCrore"] = pd.to_numeric(meta_df.get("MCap"), errors="coerce")
        meta_df["trailingPE"] = pd.to_numeric(meta_df.get("PE"), errors="coerce")
        meta_df["priceToBook"] = pd.to_numeric(meta_df.get("PB"), errors="coerce")
        meta_df["trailingEps"] = pd.to_numeric(meta_df.get("EPS"), errors="coerce")
        meta_df["priceToSalesTrailing12Months"] = pd.to_numeric(meta_df.get("PS"), errors="coerce")
        meta_df["totalCashPerShare"] = pd.to_numeric(meta_df.get("CashperShare"), errors="coerce")
        meta_df["debtToEquity"] = pd.to_numeric(meta_df.get("debtToEquity"), errors="coerce")
        meta_df["beta"] = pd.to_numeric(meta_df.get("beta"), errors="coerce")
        meta_df["PricetoCash"] = pd.to_numeric(meta_df.get("currentPrice"), errors="coerce") / meta_df["totalCashPerShare"].replace(0, np.nan)
        meta_df["update_date"] = meta_df["META_UPDATED_DATE"].fillna(today_str) if "META_UPDATED_DATE" in meta_df.columns else today_str
    else:
        meta_df = get_stock_metadata(sig_symbols)

    # Expected columns for the merge
    join_vars = [
        "SYMBOL", "currentPrice", "Capitalization", "MCapCrore", "upFrom52wlow", "debtToEquity",
        "priceToBook", "trailingPE", "trailingEps", "priceToSalesTrailing12Months",
        "PricetoCash", "update_date", "beta", "totalCashPerShare"
    ]

    # Known alternative column names that may be returned by get_stock_metadata
    COLUMN_MAP = {
        "ticker": "SYMBOL",
        "symbol": "SYMBOL",
        "price": "currentPrice",
        "marketCap": "MCapCrore",
        "capitalization": "Capitalization",
        "upFrom52wLow": "upFrom52wlow",
        "debtEquity": "debtToEquity",
        "priceToBook": "priceToBook",
        "trailingPE": "trailingPE",
        "trailingEps": "trailingEps",
        "priceToSalesTrailing12Months": "priceToSalesTrailing12Months",
        "priceToCash": "PricetoCash",
        "lastUpdate": "update_date",
        "beta": "beta",
        "cashPerShare": "totalCashPerShare",
    }
    # Rename columns if alternative names are present
    rename_dict = {src: dst for src, dst in COLUMN_MAP.items() if src in meta_df.columns and dst not in meta_df.columns}
    if rename_dict:
        meta_df = meta_df.rename(columns=rename_dict)

    # Verify necessary columns exist
    missing = [c for c in join_vars if c not in meta_df.columns]
    if missing:
        print(f"[WARN] Missing metadata columns {missing}. Using placeholder columns.")
        placeholder = pd.DataFrame(columns=join_vars)
        ema_df = ema_signal.merge(placeholder, how="left", left_on="Symbol", right_on="SYMBOL")
    else:
        ema_df = ema_signal.merge(meta_df[join_vars], how="left", left_on="Symbol", right_on="SYMBOL")

    # --- Step 4: Filtering (keep NaN MCap safe when metadata was unavailable) ---
    mcap_num = pd.to_numeric(ema_df["MCapCrore"], errors="coerce")
    ema_df = ema_df[mcap_num.isna() | (mcap_num >= 200)].copy()

    # --- Step 5: Add FnO flag ---
    # if fno is not None:
    #     ema_df = ema_df.merge(fno[["Symbol"]], how="left", on="Symbol", indicator=True)
    #     ema_df["FnO"] = np.where(ema_df["_merge"] == "both", "Yes", "No")
    #     ema_df.drop(columns=["_merge"], inplace=True)
    # else:
    #     ema_df["FnO"] = "No"

    # --- Step 6: Split final sets ---
    ema_df["Date_1"] = pd.to_datetime(ema_df["Date_1"], errors="coerce").dt.strftime("%Y-%m-%d")
    ema_df["Date_2"] = pd.to_datetime(ema_df["Date_2"], errors="coerce").dt.strftime("%Y-%m-%d")

    ema_df['trailingPE'] = pd.to_numeric(ema_df['trailingPE'], errors='coerce')
    ema_df['priceToBook'] = pd.to_numeric(ema_df['priceToBook'], errors='coerce')
    ema_df['PBXPE'] = ema_df['trailingPE'] * ema_df['priceToBook']

 
    ema_df.rename(columns={'volume_change_1': 'Vol1', 'volume_change_2': 'Vol2',
                          'MCapCrore': 'MCap', 'trailingPE': 'PE', 'priceToBook': 'PB','trailingEps':'EPS',
                          'priceToSalesTrailing12Months': 'PS','totalCashPerShare':'CashperShare'
                          ,'update_date' :'update date','CMO_1': 'Mom1','CMO_2': 'Mom2'},inplace=True)

    keep_columns = ["Symbol","signal_1","Date_1","Price_1","7dratio_1","30dratio_1","Vol1","Mom1","signal_2","Date_2",
                    "Price_2","7dratio_2","30dratio_2","Vol2","Mom2","currentPrice","Capitalization","MCap","upFrom52wlow",
                    "PE","PB","PBXPE","debtToEquity","PS","PricetoCash","EPS","CashperShare","update date","beta",
                    "AD","AD_50"]
    
    ema_df = ema_df[keep_columns]
    
    #ROund off the numeric columns
    var1 = ['Price_1','Price_2','MCap','PB','PE','EPS','PricetoCash',
        'currentPrice','PBXPE','CashperShare','Mom1','Mom2']
    var2 = ['7dratio_1','30dratio_1','Vol1','7dratio_2','30dratio_2','Vol2','PS',
        'upFrom52wlow','debtToEquity','beta']
    ema_df[var1] = ema_df[var1].round(0)
    ema_df[var2] = ema_df[var2].round(2)

    # Clean signal columns for SQLite export
    # ema_df = clean_signal_columns(ema_df)


    cutoff = (datetime.datetime.today() - datetime.timedelta(days=output_period)).strftime("%Y-%m-%d")
    rec_df = ema_df[(ema_df["Date_1"].fillna("") >= cutoff) | (ema_df["Date_2"].fillna("") >= cutoff)]

    long_stocks = rec_df[(rec_df["signal_2"] == "Golden cross") | (rec_df["signal_1"] == "Price_gt_200ema")]
    short_stocks = rec_df[ #(rec_df["FnO"] == "Yes") &
                          ((rec_df["signal_2"] == "Death cross") | (rec_df["signal_1"] == "Price_lt_200ema"))]

    print(f"✅ Final signals: {len(long_stocks)} long | {len(short_stocks)} short")
    return long_stocks, short_stocks, ema_df



def save_EMA_signal_to_db(ema_sig_df, db_path, table_name='SIGNAL_EMA_CROSS'):
    """
    Append EMA crossover signals DataFrame (from generate_ema_signals) to SQLite database.

    - Removes duplicates based on ['Symbol', 'signal_2', 'Date_2', 'update date']
    - Keeps the most recent record based on 'update date'
    - Sorts by 'Date_2' descending
    - Overwrites the table with the clean, updated version
    """

    conn = sqlite3.connect(db_path)
    success = False

    try:
        # Step 1: Load existing table (if exists)
        try:
            existing_df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
        except Exception:
            existing_df = pd.DataFrame()

        # Step 2: Normalize incoming data
        ema_sig_df = ema_sig_df.copy()
        if "Date_2" in ema_sig_df.columns:
            ema_sig_df["Date_2"] = pd.to_datetime(ema_sig_df["Date_2"], errors="coerce")
        if "Symbol" in ema_sig_df.columns:
            ema_sig_df["Symbol"] = ema_sig_df["Symbol"].astype(str).str.strip()

        # Step 3: Normalize existing data (if any)
        if not existing_df.empty:
            if "Date_2" in existing_df.columns:
                existing_df["Date_2"] = pd.to_datetime(existing_df["Date_2"], errors="coerce")
            if "Symbol" in existing_df.columns:
                existing_df["Symbol"] = existing_df["Symbol"].astype(str).str.strip()

        # Step 4: Combine both datasets
        combined_df = pd.concat([existing_df, ema_sig_df], ignore_index=True)

        # Step 5: Drop duplicates — keep latest based on update date
        if {"Symbol", "signal_2", "Date_2", "update date"}.issubset(combined_df.columns):
            combined_df.sort_values(by=["update date"], ascending=False, inplace=True)
            combined_df.drop_duplicates(
                subset=["Symbol", "signal_2", "Date_2"],
                keep="first",
                inplace=True
            )
        else:
            print("⚠️ One or more deduplication columns missing — skipping duplicate removal.")

        # Step 6: Sort by signal date descending
        if "Date_2" in combined_df.columns:
            combined_df.sort_values(by="Date_2", ascending=False, inplace=True)

        # Step 7: Write back to DB (replace)
        combined_df.to_sql(table_name, conn, if_exists="replace", index=False)
        conn.commit()

        print(f"✅ Saved {len(ema_sig_df)} new EMA signal records to {table_name}")
        print(f"📦 Table now has {len(combined_df)} total records.")
        success = True

    except Exception as e:
        print(f"❌ Error saving EMA signals: {e} ")
        success = False
        raise

    finally:
        conn.close()

    return success



import pandas as pd
import numpy as np

def clean_signal_columns(df):
    """
    Clean only the signal-related columns in a DataFrame before saving to SQLite.
    - Replace NaN/None/NaT with blank '' for text/date fields
    - Keep numeric NaNs untouched (even if dtype is misclassified)
    - Safe for SQLite export
    """

    df = df.copy()

    # Columns that should be cleaned for blanks
    text_cols = ["signal_1", "Date_1", "signal_2", "Date_2"]

    # Columns that are numeric — should never be touched
    numeric_cols = ["Price_1", "7dratio_1", "30dratio_1", "Vol1", "Mom1",
                    "Price_2", "7dratio_2", "30dratio_2", "Vol2", "Mom2"]

    # Step 1: Clean only text/date columns
    for col in text_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .replace(
                    {
                        "NaT": "",
                        "nan": "",
                        "None": "",
                        "NA": "",
                        pd.NA: "",
                        np.nan: "",
                        "<NA>": "",
                    }
                )
                .fillna("")
            )

    # Step 2: Ensure numeric columns remain numeric (no coercion)
    for col in numeric_cols:
        if col in df.columns:
            # Explicitly convert to numeric again (forces dtype correction)
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df




# ============================================================
# EXAMPLE USAGE (for notebook)
# ============================================================
if __name__ == "__main__":
    print("Run this module from your notebook like:")
    print("from src.ema_signal import generate_ema_signals")
