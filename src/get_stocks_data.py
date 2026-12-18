# get the list of NSE Listed stocks from the database
import os
import io
import urllib.request
import numpy as np
import pandas as pd
import logging
import yfinance as yf
import sqlite3
import datetime
import time

try:
    from accumulation_signal import calculate_rsi
except ImportError:
    from src.accumulation_signal import calculate_rsi

# ---------------------------
# Setup basic logging
# ---------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ---------------------------
# Database helper functions 
# ---------------------------

def get_company_symbols(db_path, ind: str = "STOCK_DETAILS", us: str = "STOCK_DETAILS_US", india_only: bool = True) -> pd.DataFrame:
    """
    Fetch company details (e.g., ticker symbols) from SQLite.
    Expects a database path.
    """
    print(db_path)
    """Create a connection to the SQLite database."""
    if not os.path.exists(db_path):
        logger.error(f"Database not found at: {db_path}")
        raise FileNotFoundError(f"Database not found at: {db_path}")

    # Get the list of company symbols from the database - Indian and US stocks
    try:
        conn = sqlite3.connect(db_path)
        ind_query = f"SELECT * FROM {ind} WHERE EXCHANGE != 'BSE' and UPDATE_DATE = (SELECT MAX(UPDATE_DATE) FROM {ind})"
        us_query = f"SELECT * FROM {us} WHERE EXCLUDE = FALSE and UPDATE_DATE = (SELECT MAX(UPDATE_DATE) FROM {us})"
        df_ind = pd.read_sql_query(ind_query, conn)
        df_us = pd.read_sql_query(us_query, conn)
        conn.close()
    except Exception as e:
        logger.error(f"Error reading stock tables from database: {e}")
        raise

    # Add .NS in Symbol names to align with yfinance API format
    df_ind['ticker'] = df_ind['SYMBOL'] + '.NS'
    df_us['ticker'] = df_us['SYMBOL']
    df_us['EXCHANGE'] = 'US'
    df_us.drop(columns=['MARKET_CAP','COUNTRY','IPO_YEAR','SECTOR','INDUSTRY','EXCLUDE'], inplace=True)

    if india_only:
        return df_ind
    else:
        # return both Indian and US stocks
        return pd.concat([df_ind, df_us], ignore_index=True)

# ----------------------------
# Yahoo Finance helper
# ----------------------------
# Download past 'raw_data_needed' year stock data 


def compute_technical_features(df):
    """
    Compute EMAs, volume averages, Wilder RSIs, A/D line, structural archetype,
    and OHLCV delivery-noise proxies per ticker/symbol on a daily OHLCV DataFrame.
    """
    if df is None or df.empty:
        return df

    group_col = "Ticker" if "Ticker" in df.columns else "Symbol"
    out = df.sort_values([group_col, "Date"]).copy()

    def _apply_group(g):
        close = pd.to_numeric(g["Close"], errors="coerce")
        high = pd.to_numeric(g["High"], errors="coerce")
        low = pd.to_numeric(g["Low"], errors="coerce")
        vol = pd.to_numeric(g["Volume"], errors="coerce").fillna(0.0)

        ema20 = close.ewm(span=20, adjust=False).mean()
        ema50 = close.ewm(span=50, adjust=False).mean()
        ema100 = close.ewm(span=100, adjust=False).mean()
        ema200 = close.ewm(span=200, adjust=False).mean()

        g["20ema"] = ema20
        g["50ema"] = ema50
        g["100ema"] = ema100
        g["200ema"] = ema200
        g["30dv"] = vol.rolling(window=30).mean()
        g["7dv"] = vol.rolling(window=7).mean()

        slope20 = (ema200 / ema200.shift(20).replace(0.0, np.nan) - 1.0) * 100.0
        g["EMA200_Slope_20d"] = slope20
        g["Stage2_Trend"] = ((close > ema20) & (ema20 > ema50) & (ema50 > ema200) & (slope20 > 0)).astype(int)

        high52 = high.rolling(252, min_periods=60).max()
        g["High_52W"] = high52
        g["Pct_From_52WH"] = ((close / high52.replace(0.0, np.nan)) - 1.0) * 100.0

        prev_close = close.shift(1)
        tr = pd.concat([
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr10 = tr.rolling(10, min_periods=5).mean()
        atr50 = tr.rolling(50, min_periods=20).mean()
        g["VCR_10_50"] = (atr10 / atr50.replace(0.0, np.nan)).clip(0.2, 3.0)

        ret240 = (close / close.shift(240).replace(0.0, np.nan) - 1.0) * 100.0
        ret180 = (close / close.shift(180).replace(0.0, np.nan) - 1.0) * 100.0
        g["Prior_12M_Ret"] = ret240.fillna(ret180)

        rsi14 = calculate_rsi(close, 14)
        rsi21 = calculate_rsi(close, 21)
        rsi21_ema = rsi21.ewm(span=21, adjust=False).mean()
        rsi50 = calculate_rsi(close, 50)
        rsi50_ema = rsi50.ewm(span=50, adjust=False).mean()

        g["RSI_14"] = rsi14
        g["RSI_21"] = rsi21
        g["RSI_21_EMA"] = rsi21_ema
        g["RSI_50"] = rsi50
        g["RSI_50_EMA"] = rsi50_ema
        g["RSI21_Cool"] = ((rsi21 >= 45.0) & (rsi21 <= rsi21_ema)).astype(int)

        hl_diff = (high - low).replace(0.0, np.nan)
        clv = ((2.0 * close - high - low) / hl_diff).fillna(0.0).clip(-1.0, 1.0)
        mf_vol = clv * vol
        ad_line = mf_vol.cumsum()
        ad_ema50 = ad_line.ewm(span=50, adjust=False).mean()
        ad_above = (ad_line > ad_ema50).astype(int)
        ad_rising = (ad_line > ad_line.shift(20)).astype(int)

        g["AD_Above_EMA50"] = ad_above
        g["AD_Rising_20d"] = ad_rising
        g["AD_OK"] = ((ad_above == 1) & (ad_rising == 1)).astype(int)
        g["CMF_60"] = mf_vol.rolling(60, min_periods=20).sum() / vol.rolling(60, min_periods=20).sum().replace(0.0, np.nan)

        up_vol = vol.where(close > prev_close, 0.0).rolling(50, min_periods=20).sum()
        dn_vol = vol.where(close < prev_close, 0.0).rolling(50, min_periods=20).sum()
        g["UD_Vol_50"] = (up_vol / dn_vol.replace(0.0, np.nan)).clip(0.0, 10.0)

        net_move = (close - close.shift(20)).abs()
        path_len = close.diff().abs().rolling(20, min_periods=10).sum().replace(0.0, np.nan)
        g["Eff_20"] = (net_move / path_len).clip(0.0, 1.0)
        return g

    return out.groupby(group_col, group_keys=False).apply(_apply_group)


def fetch_latest_nse_delivery_pct(max_lookback_days=7, timeout=8):
    """
    Failsafe fetch of NSE daily MTO (Security-wise Deliverable Positions) %
    for EQ series. Returns {SYMBOL: deliv_pct} or {} silently on error.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/plain,text/csv,*/*",
        "Referer": "https://www.nseindia.com/",
    }
    today = datetime.date.today()
    for offset in range(max_lookback_days + 1):
        dt = today - datetime.timedelta(days=offset)
        if dt.weekday() >= 5:
            continue
        url = f"https://nsearchives.nseindia.com/archives/equities/mto/MTO_{dt.strftime('%d%m%Y')}.DAT"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                text = resp.read().decode("utf-8", errors="replace")
            deliv_map = {}
            for line in text.splitlines():
                if not line.startswith("20,"):
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 7 and parts[3] == "EQ":
                    try:
                        deliv_map[parts[2].upper()] = float(parts[6])
                    except ValueError:
                        continue
            if deliv_map:
                logger.info(f"📦 Fetched NSE MTO delivery % for {len(deliv_map)} EQ stocks ({dt}).")
                return deliv_map
        except Exception:
            continue
    return {}


def fetch_stock_data(tickers, raw_data_needed=365, interval="1d"):
    """
    Fetch stock data from Yahoo Finance for the given tickers,
    calculate EMAs and rolling volume averages.

    Args:
        tickers (list[str] or str): List of tickers or single ticker symbol.
        raw_data_needed (int): Number of days of history to fetch.
        interval (str): Data interval (default: '1d').

    Returns:
        pd.DataFrame: DataFrame containing price, EMAs, volume averages, etc.
    """
    if isinstance(tickers, str):
        tickers = [tickers]

    logger.info(f"📈 Fetching data for {len(tickers)} tickers...")

    start = pd.Timestamp.today() - datetime.timedelta(days=raw_data_needed)
    end = pd.Timestamp.today()

    logger.info(f"Fetching data from {start.date()} to {end.date()}")
    start_time = time.perf_counter()

    try:
        data = yf.download(tickers, start=start, end=end, threads=True, interval=interval, auto_adjust=True, actions=True)
    except Exception as e:
        logger.error(f"Error downloading data: {e}")
        return pd.DataFrame()

    elapsed = time.perf_counter() - start_time
    logger.info(f"✅ Download completed in {elapsed:.2f} seconds")

    # Handle case: no data fetched
    if data.empty:
        logger.warning("No data returned by yfinance.")
        return pd.DataFrame()

    # Stack multi-index DataFrame into long format
    df = (
        data.stack()
        .reset_index()
        .rename(columns={"level_1": "Ticker"})
        .sort_values(["Ticker", "Date"])
    )

    # --- Technical indicators & structural features ---
    df = compute_technical_features(df)

    # Clean up symbol names
    df["Symbol"] = df["Ticker"].str.replace(".NS", "", regex=False)

    df.reset_index(drop=True, inplace=True)
    logger.info(f"📊 Final dataset: {len(df):,} rows from {df['Date'].min().date()} to {df['Date'].max().date()}")

    return df


# Function to update STOCK_PRICES table in the database with latest stock prices for all stocks in STOCK_DETAILS table-
def update_current_stock_prices(db_path, stock_df_latest, include_delivery=True):
    """
    Update the STOCK_PRICES table in the database with the latest available
    non-null stock prices and live technical snapshot per symbol.

    Args:
        db_path (str): Path to the SQLite database.
        stock_df_latest (pd.DataFrame): DataFrame containing stock price data to be updated.
        include_delivery (bool): Whether to attempt failsafe NSE MTO delivery % enrichment.
    """
    logger.info("🔄 Updating STOCK_PRICES table with latest stock prices...")

    extra_tech_cols = [
        "20ema", "50ema", "100ema", "200ema", "30dv", "7dv",
        "EMA200_Slope_20d", "Stage2_Trend", "High_52W", "Pct_From_52WH",
        "VCR_10_50", "Prior_12M_Ret", "RSI_14", "RSI_21", "RSI_21_EMA",
        "RSI_50", "RSI_50_EMA", "RSI21_Cool", "AD_Above_EMA50",
        "AD_Rising_20d", "AD_OK", "CMF_60", "UD_Vol_50", "Eff_20",
    ]

    try:
        conn = sqlite3.connect(db_path)
        # Read the latest STOCK_DETAILS snapshot across all exchanges, preferring BOTH/NSE over BSE
        stock_details = pd.read_sql(
            "SELECT * FROM STOCK_DETAILS WHERE UPDATE_DATE = (SELECT MAX(UPDATE_DATE) FROM STOCK_DETAILS);",
            conn,
        )

        # Take the latest available non-null Close row per Symbol
        df_latest = stock_df_latest.dropna(subset=["Close"]).copy()
        df_latest["Date"] = pd.to_datetime(df_latest["Date"], errors="coerce")
        df_latest["_sym_upper"] = df_latest["Symbol"].astype(str).str.strip().str.upper()
        df_latest = (
            df_latest.sort_values("Date")
            .groupby("_sym_upper", as_index=False)
            .last()
        )

        stock_details["_sym_upper"] = stock_details["SYMBOL"].astype(str).str.strip().str.upper()
        ex_prio = {"BOTH": 0, "NSE": 1, "BSE": 2}
        stock_details["_ex_prio"] = stock_details["EXCHANGE"].astype(str).str.strip().str.upper().map(ex_prio).fillna(3)
        stock_details = stock_details.sort_values("_ex_prio").drop_duplicates(subset=["_sym_upper"])

        # Join the latest stock prices
        joined_df = pd.merge(stock_details, df_latest, on="_sym_upper", how="inner")
        base_cols = ['ISIN_NUMBER', 'SYMBOL', 'EXCHANGE', 'Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        present_tech = [c for c in extra_tech_cols if c in joined_df.columns]
        joined_df = joined_df[base_cols + present_tech].copy()
        joined_df['Date'] = pd.to_datetime(joined_df['Date'], errors='coerce').dt.strftime('%Y-%m-%d %H:%M:%S')
        joined_df['UPDATE_DATE'] = datetime.datetime.now().strftime('%Y-%m-%d')
        joined_df = joined_df[joined_df['Close'].notna()].drop_duplicates(subset=['SYMBOL'])

        if include_delivery:
            deliv_map = fetch_latest_nse_delivery_pct()
            if deliv_map:
                joined_df["Delivery_Pct"] = joined_df["SYMBOL"].astype(str).str.strip().str.upper().map(deliv_map)

        # Preserve last known prices for symbols not in the current batch
        try:
            existing_df = pd.read_sql("SELECT * FROM STOCK_PRICES;", conn)
        except Exception:
            existing_df = pd.DataFrame()

        if not existing_df.empty:
            existing_df["_sym_upper"] = existing_df["SYMBOL"].astype(str).str.strip().str.upper()
            joined_df["_sym_upper"] = joined_df["SYMBOL"].astype(str).str.strip().str.upper()
            merged_df = pd.concat([existing_df, joined_df], ignore_index=True)
            merged_df = merged_df.drop_duplicates(subset=["_sym_upper"], keep="last").drop(columns=["_sym_upper"])
        else:
            merged_df = joined_df

        merged_df.to_sql("STOCK_PRICES", conn, if_exists="replace", index=False)
        logger.info(f"✅ STOCK_PRICES table updated successfully ({len(joined_df)} refreshed, {len(merged_df)} total symbols).")
    except Exception as e:
        logger.error(f"Error updating STOCK_PRICES: {e}")
        raise
    finally:
        conn.close()

    logger.info(f"📊 STOCK_PRICES table updated for : {df_latest['Date'].max().date() if not df_latest.empty else 'N/A'}")