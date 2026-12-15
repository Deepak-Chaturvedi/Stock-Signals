# get the list of NSE Listed stocks from the database
import os
import pandas as pd
import logging
import yfinance as yf
import sqlite3
import datetime
import time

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

    # --- Technical indicators ---
    df["20ema"] = df.groupby("Ticker")["Close"].transform(lambda x: x.ewm(span=20, adjust=False).mean())
    df["50ema"] = df.groupby("Ticker")["Close"].transform(lambda x: x.ewm(span=50, adjust=False).mean())
    df["100ema"] = df.groupby("Ticker")["Close"].transform(lambda x: x.ewm(span=100, adjust=False).mean())
    df["200ema"] = df.groupby("Ticker")["Close"].transform(lambda x: x.ewm(span=200, adjust=False).mean())
    df["30dv"] = df.groupby("Ticker")["Volume"].transform(lambda x: x.rolling(window=30).mean())
    df["7dv"] = df.groupby("Ticker")["Volume"].transform(lambda x: x.rolling(window=7).mean())

    # Clean up symbol names
    df["Symbol"] = df["Ticker"].str.replace(".NS", "", regex=False)

    df.reset_index(drop=True, inplace=True)
    logger.info(f"📊 Final dataset: {len(df):,} rows from {df['Date'].min().date()} to {df['Date'].max().date()}")

    return df


# Function to update STOCK_PRICES table in the database with latest stock prices for all stocks in STOCK_DETAILS table-
def update_current_stock_prices(db_path, stock_df_latest):
    """
    Update the STOCK_PRICES table in the database with the latest available
    non-null stock prices per symbol.

    Args:
        db_path (str): Path to the SQLite database.
        stock_df_latest (pd.DataFrame): DataFrame containing stock price data to be updated.
    """
    logger.info("🔄 Updating STOCK_PRICES table with latest stock prices...")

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
        joined_df = joined_df[['ISIN_NUMBER', 'SYMBOL', 'EXCHANGE', 'Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
        joined_df['Date'] = pd.to_datetime(joined_df['Date'], errors='coerce').dt.strftime('%Y-%m-%d %H:%M:%S')
        joined_df['UPDATE_DATE'] = datetime.datetime.now().strftime('%Y-%m-%d')
        joined_df = joined_df[joined_df['Close'].notna()].drop_duplicates(subset=['SYMBOL'])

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