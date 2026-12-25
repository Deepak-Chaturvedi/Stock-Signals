# get the list of NSE Listed stocks from the database
import os
import io
import urllib.request
import numpy as np
import pandas as pd
import logging
try:
    import yfinance as yf
except ImportError:
    yf = None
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


STANDARD_SPLIT_RATIOS = (
    2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 50.0, 100.0
)


def _snap_split_factor(raw_ratio, tol=0.10):
    """Snap an overnight drop ratio to a standard corporate-action factor if within tol."""
    for std in STANDARD_SPLIT_RATIOS:
        if abs(raw_ratio - std) / std <= tol:
            return float(std)
    return round(float(raw_ratio), 4)


def sanitize_unadjusted_splits(df):
    """
    Detect and back-adjust unadjusted overnight corporate-action discontinuities
    (stock splits, bonuses, demergers) where Yahoo Finance lagged or omitted the
    split adjustment while recent bars (or NSE Bhavcopy) reflect post-split prices.

    Conservative guards to avoid false triggers on crashes or data glitches:
    - Only inspects bars with Stock Splits == 0 / NaN
    - Date gap <= 10 calendar days (excludes multi-month delisting/suspension gaps)
    - prev_Close / cur_Close >= 1.85 AND prev_Close / cur_Open >= 1.75
      (exceeds NSE's 20% daily circuit limit and proves an overnight gap at open)
    - |cur_Close - cur_Open| / cur_Open <= 0.25 (normal intraday range)
    - If a next bar exists, next_Close / cur_Close < 1.50 (not a 1-day corrupt quote)
    """
    if df is None or df.empty or "Close" not in df.columns or "Date" not in df.columns:
        return df

    group_col = "Ticker" if "Ticker" in df.columns else "Symbol"
    if group_col not in df.columns:
        return df

    out = df.sort_values([group_col, "Date"]).copy().reset_index(drop=True)
    if "Stock Splits" not in out.columns:
        out["Stock Splits"] = 0.0

    ohlc_cols = [c for c in ("Open", "High", "Low", "Close") if c in out.columns]
    has_vol = "Volume" in out.columns
    repaired_events = 0

    for _, grp in out.groupby(group_col, sort=False):
        idxs = grp.index.values
        n = len(idxs)
        if n < 2:
            continue

        dates = pd.to_datetime(out.loc[idxs, "Date"], errors="coerce").values
        closes = pd.to_numeric(out.loc[idxs, "Close"], errors="coerce").values.astype(float)
        opens = (
            pd.to_numeric(out.loc[idxs, "Open"], errors="coerce").values.astype(float)
            if "Open" in out.columns
            else closes.copy()
        )
        splits = pd.to_numeric(out.loc[idxs, "Stock Splits"], errors="coerce").fillna(0.0).values.astype(float)

        for i in range(1, n):
            if splits[i] > 0.0:
                continue
            prev_c = closes[i - 1]
            cur_c = closes[i]
            cur_o = opens[i] if (not np.isnan(opens[i]) and opens[i] > 0.0) else cur_c
            if np.isnan(prev_c) or np.isnan(cur_c) or np.isnan(cur_o) or prev_c <= 0.0 or cur_c <= 0.0 or cur_o <= 0.0:
                continue

            # Date gap guard (<= 10 calendar days)
            if pd.isna(dates[i]) or pd.isna(dates[i - 1]):
                continue
            gap_days = int((pd.Timestamp(dates[i]) - pd.Timestamp(dates[i - 1])).days)
            if gap_days <= 0 or gap_days > 10:
                continue

            ratio_c = prev_c / cur_c
            ratio_o = prev_c / cur_o
            if ratio_c < 1.85 or ratio_o < 1.75:
                continue

            if abs(cur_c - cur_o) / cur_o > 0.25:
                continue

            # Persistence guard against 1-day corrupt quote
            if i + 1 < n:
                next_c = closes[i + 1]
                if not np.isnan(next_c) and next_c > 0.0 and (next_c / cur_c) >= 1.50:
                    continue

            factor = _snap_split_factor(ratio_o)
            prior_idxs = idxs[:i]
            for col in ohlc_cols:
                out.loc[prior_idxs, col] = pd.to_numeric(out.loc[prior_idxs, col], errors="coerce") / factor
            if has_vol:
                out.loc[prior_idxs, "Volume"] = pd.to_numeric(out.loc[prior_idxs, "Volume"], errors="coerce") * factor
            out.at[idxs[i], "Stock Splits"] = factor

            # Keep local arrays in sync if a ticker had multiple splits in the window
            closes[:i] = closes[:i] / factor
            opens[:i] = opens[:i] / factor
            splits[i] = factor
            repaired_events += 1

    if repaired_events > 0:
        logger.info(f"🔧 Repaired {repaired_events} unadjusted corporate-action split/bonus gap(s) before EMA calculation.")
    return out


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


def parse_nse_mto_text(text):
    """Parse NSE MTO .DAT text and return {SYMBOL: deliv_pct} for EQ series."""
    deliv_map = {}
    if not text:
        return deliv_map
    for line in text.splitlines():
        if not line.startswith("20,"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 7 and parts[3] == "EQ":
            try:
                deliv_map[parts[2].upper()] = float(parts[6])
            except ValueError:
                continue
    return deliv_map


def parse_nse_bhavcopy_csv(raw_bytes_or_text):
    """
    Parse an NSE Full Bhavcopy CSV (sec_bhavdata_full_DDMMYYYY.csv) strictly
    in-memory into the exact OHLCV schema produced by fetch_stock_data().
    Filters to equity series with priority EQ > BE > BZ > SM > ST and applies
    data-integrity guards to dates, prices, and volume.
    """
    out_cols = [
        "Date", "Ticker", "Open", "High", "Low", "Close",
        "Volume", "Dividends", "Stock Splits", "Symbol",
    ]
    if raw_bytes_or_text is None:
        return pd.DataFrame(columns=out_cols)
    try:
        if isinstance(raw_bytes_or_text, (bytes, bytearray)):
            if not raw_bytes_or_text:
                return pd.DataFrame(columns=out_cols)
            bdf = pd.read_csv(io.BytesIO(raw_bytes_or_text))
        else:
            if not str(raw_bytes_or_text).strip():
                return pd.DataFrame(columns=out_cols)
            bdf = pd.read_csv(io.StringIO(str(raw_bytes_or_text)))
    except Exception:
        return pd.DataFrame(columns=out_cols)

    if bdf.empty:
        return pd.DataFrame(columns=out_cols)

    bdf.columns = [str(c).strip() for c in bdf.columns]
    required = {"SYMBOL", "SERIES", "DATE1", "CLOSE_PRICE"}
    if not required.issubset(set(bdf.columns)):
        return pd.DataFrame(columns=out_cols)

    series_prio = {"EQ": 0, "BE": 1, "BZ": 2, "SM": 3, "ST": 4}
    bdf = bdf.copy()
    bdf["SYMBOL"] = bdf["SYMBOL"].astype(str).str.strip().str.upper()
    bdf["SERIES"] = bdf["SERIES"].astype(str).str.strip().str.upper()
    bdf = bdf[bdf["SYMBOL"].ne("") & bdf["SERIES"].isin(series_prio)].copy()
    if bdf.empty:
        return pd.DataFrame(columns=out_cols)

    bdf["_sprio"] = bdf["SERIES"].map(series_prio).astype(int)
    bdf = bdf.sort_values(["SYMBOL", "_sprio"]).drop_duplicates(subset=["SYMBOL"], keep="first")

    dt_series = pd.to_datetime(bdf["DATE1"].astype(str).str.strip(), errors="coerce")
    if getattr(dt_series.dt, "tz", None) is not None:
        dt_series = dt_series.dt.tz_localize(None)
    dt_series = dt_series.dt.normalize()

    close_s = pd.to_numeric(bdf["CLOSE_PRICE"], errors="coerce").astype("float64")
    open_s = pd.to_numeric(bdf["OPEN_PRICE"], errors="coerce").astype("float64") if "OPEN_PRICE" in bdf.columns else pd.Series(np.nan, index=bdf.index, dtype="float64")
    high_s = pd.to_numeric(bdf["HIGH_PRICE"], errors="coerce").astype("float64") if "HIGH_PRICE" in bdf.columns else pd.Series(np.nan, index=bdf.index, dtype="float64")
    low_s = pd.to_numeric(bdf["LOW_PRICE"], errors="coerce").astype("float64") if "LOW_PRICE" in bdf.columns else pd.Series(np.nan, index=bdf.index, dtype="float64")
    vol_s = pd.to_numeric(bdf["TTL_TRD_QNTY"], errors="coerce").astype("float64") if "TTL_TRD_QNTY" in bdf.columns else pd.Series(0.0, index=bdf.index, dtype="float64")

    valid_mask = dt_series.notna() & close_s.notna() & (close_s > 0)
    if not valid_mask.any():
        return pd.DataFrame(columns=out_cols)

    bdf = bdf.loc[valid_mask].copy()
    dt_series = dt_series.loc[valid_mask]
    close_s = close_s.loc[valid_mask]
    open_s = open_s.loc[valid_mask]
    high_s = high_s.loc[valid_mask]
    low_s = low_s.loc[valid_mask]
    vol_s = vol_s.loc[valid_mask].fillna(0.0).clip(lower=0.0)

    open_s = open_s.where(open_s.notna() & (open_s > 0), close_s)
    oc_max = pd.concat([open_s, close_s], axis=1).max(axis=1)
    oc_min = pd.concat([open_s, close_s], axis=1).min(axis=1)
    high_s = high_s.where(high_s.notna() & (high_s > 0), oc_max)
    low_s = low_s.where(low_s.notna() & (low_s > 0), oc_min)
    high_s = pd.concat([high_s, oc_max], axis=1).max(axis=1)
    low_s = pd.concat([low_s, oc_min], axis=1).min(axis=1)

    sym_s = bdf["SYMBOL"].astype(str)
    out = pd.DataFrame({
        "Date": dt_series.values,
        "Ticker": (sym_s + ".NS").values,
        "Open": open_s.astype("float64").values,
        "High": high_s.astype("float64").values,
        "Low": low_s.astype("float64").values,
        "Close": close_s.astype("float64").values,
        "Volume": vol_s.astype("float64").values,
        "Dividends": np.zeros(len(bdf), dtype="float64"),
        "Stock Splits": np.zeros(len(bdf), dtype="float64"),
        "Symbol": sym_s.values,
    })
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.normalize()
    return out.reset_index(drop=True)


def fetch_latest_nse_bhavcopy(max_lookback_days=7, timeout=12):
    """
    Failsafe in-memory fetch of the latest NSE Full Bhavcopy CSV
    (sec_bhavdata_full_DDMMYYYY.csv). Never writes any file to disk.
    Returns (bhav_df, 'YYYY-MM-DD') or (empty DataFrame, None) on error.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "*/*",
        "Referer": "https://www.nseindia.com/",
    }
    today = datetime.date.today()
    for offset in range(max_lookback_days + 1):
        dt = today - datetime.timedelta(days=offset)
        if dt.weekday() >= 5:
            continue
        url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{dt.strftime('%d%m%Y')}.csv"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
            bhav_df = parse_nse_bhavcopy_csv(raw_bytes)
            if not bhav_df.empty:
                dt_str = dt.strftime("%Y-%m-%d")
                logger.info(f"📦 Fetched NSE Bhavcopy EOD prices for {len(bhav_df)} stocks ({dt_str}, in-memory).")
                return bhav_df, dt_str
        except Exception:
            continue
    return pd.DataFrame(), None


def fetch_latest_nse_delivery_with_date(max_lookback_days=7, timeout=8):
    """
    Failsafe fetch of NSE daily MTO (Security-wise Deliverable Positions) %
    for EQ series. Returns ({SYMBOL: deliv_pct}, 'YYYY-MM-DD') or ({}, None) on error.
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
            deliv_map = parse_nse_mto_text(text)
            if deliv_map:
                dt_str = dt.strftime("%Y-%m-%d")
                logger.info(f"📦 Fetched NSE MTO delivery % for {len(deliv_map)} EQ stocks ({dt_str}).")
                return deliv_map, dt_str
        except Exception:
            continue
    return {}, None


def fetch_latest_nse_delivery_pct(max_lookback_days=7, timeout=8):
    """
    Failsafe fetch of NSE daily MTO (Security-wise Deliverable Positions) %
    for EQ series. Returns {SYMBOL: deliv_pct} or {} silently on error.
    """
    deliv_map, _ = fetch_latest_nse_delivery_with_date(
        max_lookback_days=max_lookback_days, timeout=timeout
    )
    return deliv_map


def fetch_nse_delivery_history(lookback_calendar_days=110, cache_dir="data/backups/delivery_cache", timeout=8):
    """
    Fetch historical weekday NSE MTO .DAT files over lookback_calendar_days,
    reusing cached files under cache_dir. Skips weekends and 404 holidays.
    Returns sorted list of ('YYYY-MM-DD', {SYMBOL: deliv_pct}).
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/plain,text/csv,*/*",
        "Referer": "https://www.nseindia.com/",
    }
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    today = datetime.date.today()
    start_dt = today - datetime.timedelta(days=lookback_calendar_days)
    history = []
    dt = start_dt
    fetched_net = 0
    cache_hits = 0
    while dt <= today:
        if dt.weekday() < 5:
            tag = dt.strftime("%d%m%Y")
            dt_str = dt.strftime("%Y-%m-%d")
            cache_path = os.path.join(cache_dir, f"MTO_{tag}.DAT") if cache_dir else None
            text = None
            if cache_path and os.path.exists(cache_path) and os.path.getsize(cache_path) > 0:
                try:
                    with open(cache_path, "r", encoding="utf-8", errors="replace") as fh:
                        text = fh.read()
                    cache_hits += 1
                except Exception:
                    text = None
            if text is None:
                url = f"https://nsearchives.nseindia.com/archives/equities/mto/MTO_{tag}.DAT"
                try:
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        text = resp.read().decode("utf-8", errors="replace")
                    if text and "20," in text:
                        if cache_path:
                            with open(cache_path, "w", encoding="utf-8") as fh:
                                fh.write(text)
                        fetched_net += 1
                    else:
                        text = None
                except Exception:
                    text = None
            if text:
                dmap = parse_nse_mto_text(text)
                if dmap:
                    history.append((dt_str, dmap))
        dt += datetime.timedelta(days=1)
    history.sort(key=lambda x: x[0])
    logger.info(
        f"📦 NSE MTO history loaded: {len(history)} trading days "
        f"(cache={cache_hits}, network={fetched_net})."
    )
    return history


def compute_delivery_emas(history):
    """
    Compute rolling Delivery % EMAs (5d / 20d / 50d) and spike ratio from a
    chronologically sorted list of ('YYYY-MM-DD', {SYMBOL: deliv_pct}).
    Returns DataFrame with Symbol, Delivery_Pct, Deliv_EMA5, Deliv_EMA20,
    Deliv_EMA50, Deliv_Spike, Deliv_Days, Deliv_Updated_Date.
    """
    if not history:
        return pd.DataFrame(
            columns=[
                "Symbol", "Delivery_Pct", "Deliv_EMA5", "Deliv_EMA20",
                "Deliv_EMA50", "Deliv_Spike", "Deliv_Days", "Deliv_Updated_Date",
            ]
        )
    a5, a20, a50 = 2.0 / 6.0, 2.0 / 21.0, 2.0 / 51.0
    state = {}
    for dt_str, dmap in sorted(history, key=lambda x: x[0]):
        if not dmap:
            continue
        for raw_sym, raw_val in dmap.items():
            sym = str(raw_sym).strip().upper()
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                continue
            if not sym or np.isnan(val):
                continue
            if sym not in state:
                state[sym] = {
                    "last": val,
                    "ema5": val,
                    "ema20": val,
                    "ema50": val,
                    "days": 1,
                    "date": dt_str,
                }
            else:
                st = state[sym]
                if dt_str <= st["date"]:
                    continue
                st["last"] = val
                st["ema5"] = a5 * val + (1.0 - a5) * st["ema5"]
                st["ema20"] = a20 * val + (1.0 - a20) * st["ema20"]
                st["ema50"] = a50 * val + (1.0 - a50) * st["ema50"]
                st["days"] += 1
                st["date"] = dt_str

    rows = []
    for sym, st in state.items():
        spike = round(st["last"] / st["ema20"], 2) if st["ema20"] > 0 else np.nan
        rows.append({
            "Symbol": sym,
            "Delivery_Pct": round(st["last"], 2),
            "Deliv_EMA5": round(st["ema5"], 2),
            "Deliv_EMA20": round(st["ema20"], 2),
            "Deliv_EMA50": round(st["ema50"], 2),
            "Deliv_Spike": spike,
            "Deliv_Days": int(st["days"]),
            "Deliv_Updated_Date": st["date"],
        })
    return pd.DataFrame(rows)


def apply_incremental_delivery_ema(df, deliv_map, mto_date_str):
    """
    Idempotently update Delivery_Pct, Deliv_EMA5, Deliv_EMA20, Deliv_EMA50,
    Deliv_Spike, Deliv_Days, and Deliv_Updated_Date on a STOCK_PRICES DataFrame.
    Skips any symbol whose Deliv_Updated_Date >= mto_date_str.
    """
    out = df.copy()
    deliv_cols = [
        "Delivery_Pct", "Deliv_EMA5", "Deliv_EMA20", "Deliv_EMA50",
        "Deliv_Spike", "Deliv_Days", "Deliv_Updated_Date",
    ]
    for col in deliv_cols:
        if col not in out.columns:
            out[col] = None if col == "Deliv_Updated_Date" else np.nan

    if not deliv_map or not mto_date_str:
        return out

    a5, a20, a50 = 2.0 / 6.0, 2.0 / 21.0, 2.0 / 51.0
    sym_col = "SYMBOL" if "SYMBOL" in out.columns else "Symbol"

    for idx in out.index:
        sym = str(out.at[idx, sym_col] or "").strip().upper()
        if sym not in deliv_map:
            continue
        prev_dt = out.at[idx, "Deliv_Updated_Date"]
        prev_dt_str = str(prev_dt)[:10] if pd.notna(prev_dt) and prev_dt else ""
        if prev_dt_str and mto_date_str <= prev_dt_str:
            continue

        val = float(deliv_map[sym])
        prev_e5 = pd.to_numeric(out.at[idx, "Deliv_EMA5"], errors="coerce")
        prev_e20 = pd.to_numeric(out.at[idx, "Deliv_EMA20"], errors="coerce")
        prev_e50 = pd.to_numeric(out.at[idx, "Deliv_EMA50"], errors="coerce")
        prev_days = pd.to_numeric(out.at[idx, "Deliv_Days"], errors="coerce")

        e5 = (a5 * val + (1.0 - a5) * float(prev_e5)) if pd.notna(prev_e5) else val
        e20 = (a20 * val + (1.0 - a20) * float(prev_e20)) if pd.notna(prev_e20) else val
        e50 = (a50 * val + (1.0 - a50) * float(prev_e50)) if pd.notna(prev_e50) else val
        days = (int(prev_days) + 1) if pd.notna(prev_days) and prev_days > 0 else 1
        spike = round(val / e20, 2) if e20 > 0 else np.nan

        out.at[idx, "Delivery_Pct"] = round(val, 2)
        out.at[idx, "Deliv_EMA5"] = round(e5, 2)
        out.at[idx, "Deliv_EMA20"] = round(e20, 2)
        out.at[idx, "Deliv_EMA50"] = round(e50, 2)
        out.at[idx, "Deliv_Spike"] = spike
        out.at[idx, "Deliv_Days"] = days
        out.at[idx, "Deliv_Updated_Date"] = mto_date_str
    return out


def _stack_yf_download(data, batch_tickers):
    """
    Normalize a yfinance download() result (MultiIndex or flat single-ticker)
    into long-format rows and immediately drop phantom NaN/non-positive Close rows.
    """
    if data is None or data.empty:
        return pd.DataFrame()

    price_fields = {"Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"}
    frames = []

    if isinstance(data.columns, pd.MultiIndex):
        lvl0 = set(str(x) for x in data.columns.get_level_values(0).unique())
        lvl1 = set(str(x) for x in data.columns.get_level_values(1).unique())
        if lvl0 & price_fields:
            # Layout: (Field, Ticker)
            for t in data.columns.get_level_values(1).unique():
                sub = data.xs(t, axis=1, level=1).copy()
                if "Close" not in sub.columns:
                    continue
                sub["Ticker"] = str(t)
                frames.append(sub.reset_index())
        elif lvl1 & price_fields:
            # Layout: (Ticker, Field)
            for t in data.columns.get_level_values(0).unique():
                sub = data[t].copy()
                if "Close" not in sub.columns:
                    continue
                sub["Ticker"] = str(t)
                frames.append(sub.reset_index())
        else:
            return pd.DataFrame()
    else:
        sub = data.copy()
        if "Close" not in sub.columns:
            return pd.DataFrame()
        t_name = str(batch_tickers[0]) if batch_tickers else "UNKNOWN"
        sub["Ticker"] = t_name
        frames.append(sub.reset_index())

    if not frames:
        return pd.DataFrame()

    long_df = pd.concat(frames, ignore_index=True, sort=False)
    if "Date" not in long_df.columns:
        dt_col = long_df.columns[0]
        long_df = long_df.rename(columns={dt_col: "Date"})

    dt_series = pd.to_datetime(long_df["Date"], errors="coerce")
    if dt_series.dt.tz is not None:
        dt_series = dt_series.dt.tz_localize(None)
    long_df["Date"] = dt_series

    long_df["Close"] = pd.to_numeric(long_df["Close"], errors="coerce")
    long_df = long_df[long_df["Date"].notna() & long_df["Close"].notna() & (long_df["Close"] > 0)].copy()
    if long_df.empty:
        return pd.DataFrame()

    keep_cols = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]
    for opt_col in ("Dividends", "Stock Splits"):
        if opt_col in long_df.columns:
            keep_cols.append(opt_col)
    present_cols = [c for c in keep_cols if c in long_df.columns]
    return long_df[present_cols].reset_index(drop=True)


def fetch_stock_data(
    tickers,
    raw_data_needed=365,
    interval="1d",
    batch_size=100,
    pause_sec=1.5,
    threads=8,
    timeout=20,
    include_bhavcopy=True,
):
    """
    Fetch stock data from Yahoo Finance (yfinance 1.3.0) in rate-limit-safe
    batches, omitting `end` so Yahoo returns up to the latest available trading day
    without exclusive-date clipping. Overlays the official NSE Full Bhavcopy EOD
    bar in-memory (zero files written to disk) before computing technical
    indicators, and skips redundant stale-ticker Yahoo retries when Bhavcopy
    already covers those `.NS` tickers for the latest trading day.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    tickers = [str(t).strip() for t in tickers if str(t).strip()]
    if not tickers:
        return pd.DataFrame()

    logger.info(f"📈 Fetching data for {len(tickers)} tickers...")

    start_str = (pd.Timestamp.today() - datetime.timedelta(days=raw_data_needed)).strftime("%Y-%m-%d")

    logger.info(f"Fetching data from {start_str} to latest available (batch_size={batch_size}, threads={threads}, timeout={timeout})")
    start_time = time.perf_counter()

    if yf is None:
        logger.error("yfinance is not available in this Python environment.")
        return pd.DataFrame()

    def _download_batches(ticker_list, chunk_size, sleep_s, n_threads):
        chunks = []
        seen = set()
        total_chunks = (len(ticker_list) + chunk_size - 1) // chunk_size
        for i in range(0, len(ticker_list), chunk_size):
            batch = ticker_list[i:i + chunk_size]
            try:
                raw = yf.download(
                    batch,
                    start=start_str,
                    interval=interval,
                    threads=n_threads,
                    timeout=timeout,
                    progress=False,
                    auto_adjust=True,
                    actions=True,
                )
                stacked = _stack_yf_download(raw, batch)
                if not stacked.empty:
                    chunks.append(stacked)
                    seen.update(stacked["Ticker"].astype(str).unique().tolist())
            except Exception as e:
                logger.warning(f"Batch download error ({len(batch)} tickers): {e}")
            if sleep_s > 0 and i + chunk_size < len(ticker_list):
                time.sleep(sleep_s)
        logger.info(f"Fetched {len(seen)}/{len(ticker_list)} tickers across {total_chunks} batch(es).")
        return chunks, seen

    all_chunks, received = _download_batches(
        tickers, max(1, int(batch_size)), float(pause_sec), threads
    )

    bhav_df = pd.DataFrame()
    bhav_date_str = None
    bhav_ts = None
    bhav_tickers = set()
    requested_set = set(tickers)
    has_ns_tickers = any(t.upper().endswith(".NS") for t in tickers)
    if include_bhavcopy and has_ns_tickers:
        raw_bhav, bhav_date_str = fetch_latest_nse_bhavcopy()
        if not raw_bhav.empty and bhav_date_str:
            bhav_df = raw_bhav[raw_bhav["Ticker"].isin(requested_set)].copy()
            if not bhav_df.empty:
                bhav_ts = pd.Timestamp(bhav_date_str).normalize()
                bhav_tickers = set(bhav_df["Ticker"].astype(str).tolist())

    missing = [t for t in tickers if t not in received]
    stale = []
    latest_market_date = None
    if all_chunks:
        pass1_df = pd.concat(all_chunks, ignore_index=True, sort=False)
        pass1_dt = pd.to_datetime(pass1_df["Date"], errors="coerce")
        if pass1_dt.notna().any():
            max_dates = pass1_df.assign(_dt=pass1_dt).groupby("Ticker")["_dt"].max()
            latest_market_date = max_dates.max()
            latest_cnt = int((max_dates == latest_market_date).sum())
            min_threshold = max(1, min(20, int(np.ceil(0.05 * len(max_dates)))))
            if latest_cnt >= min_threshold:
                stale_set = set(max_dates[max_dates < latest_market_date].index.astype(str).tolist())
                stale = [t for t in tickers if t in stale_set]

    stale_skipped_bhav = 0
    if stale and bhav_ts is not None and bhav_tickers and (latest_market_date is None or bhav_ts >= latest_market_date):
        kept_stale = [t for t in stale if t not in bhav_tickers]
        stale_skipped_bhav = len(stale) - len(kept_stale)
        stale = kept_stale
        if stale_skipped_bhav > 0:
            logger.info(
                f"⚡ Skipping Yahoo stale retry for {stale_skipped_bhav} .NS ticker(s) "
                f"covered by NSE Bhavcopy ({bhav_date_str})."
            )

    retry_tickers = []
    retry_seen_list = set()
    for t in missing + stale:
        if t not in retry_seen_list:
            retry_seen_list.add(t)
            retry_tickers.append(t)

    if retry_tickers:
        retry_size = min(40, max(1, int(batch_size)))
        retry_threads = min(4, int(threads)) if isinstance(threads, int) and not isinstance(threads, bool) else 4
        retry_sleep = max(float(pause_sec), 2.0)
        logger.info(
            f"🔁 Retrying {len(retry_tickers)} tickers ({len(missing)} missing, {len(stale)} stale) "
            f"in batches of {retry_size} (threads={retry_threads}, pause={retry_sleep}s)..."
        )
        retry_chunks, retry_seen = _download_batches(
            retry_tickers, retry_size, retry_sleep, retry_threads
        )
        if retry_chunks:
            all_chunks.extend(retry_chunks)
            missing_recovered = len([t for t in missing if t in retry_seen])
            stale_recovered = 0
            if stale and latest_market_date is not None:
                retry_df = pd.concat(retry_chunks, ignore_index=True, sort=False)
                retry_max = retry_df.assign(_dt=pd.to_datetime(retry_df["Date"], errors="coerce")).groupby("Ticker")["_dt"].max()
                stale_recovered = int((retry_max.reindex(stale) == latest_market_date).fillna(False).sum())
            logger.info(
                f"✅ Retry recovered {missing_recovered}/{len(missing)} missing and "
                f"{stale_recovered}/{len(stale)} stale tickers."
            )
            received.update(retry_seen)

    elapsed = time.perf_counter() - start_time
    logger.info(f"✅ Download completed in {elapsed:.2f} seconds ({len(received)}/{len(tickers)} tickers)")

    if not all_chunks and bhav_df.empty:
        logger.warning("No data returned by yfinance or NSE Bhavcopy.")
        return pd.DataFrame()

    df = pd.concat(all_chunks, ignore_index=True, sort=False) if all_chunks else pd.DataFrame()
    if not df.empty:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.normalize()
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df[df["Date"].notna() & df["Close"].notna() & (df["Close"] > 0)].copy()
        df = df.sort_values(["Ticker", "Date"]).drop_duplicates(subset=["Ticker", "Date"], keep="last")

    # Overlay official NSE Bhavcopy EOD rows before computing technical features
    if not bhav_df.empty and bhav_ts is not None:
        if not df.empty:
            # Preserve any non-zero Dividends / Stock Splits reported by Yahoo for the same (Ticker, Date)
            same_day_yf = df[df["Date"] == bhav_ts]
            if not same_day_yf.empty:
                for ca_col in ("Dividends", "Stock Splits"):
                    if ca_col in same_day_yf.columns:
                        ca_vals = pd.to_numeric(same_day_yf[ca_col], errors="coerce").fillna(0.0)
                        nonzero = ca_vals[ca_vals != 0.0]
                        if not nonzero.empty:
                            ca_map = dict(zip(same_day_yf.loc[nonzero.index, "Ticker"].astype(str), nonzero.values))
                            mapped = bhav_df["Ticker"].astype(str).map(ca_map)
                            bhav_df[ca_col] = mapped.fillna(0.0).astype("float64")
            for col in ("Dividends", "Stock Splits"):
                if col not in df.columns:
                    df[col] = 0.0
            bhav_aligned = bhav_df.reindex(columns=[c for c in df.columns if c in bhav_df.columns] + [c for c in bhav_df.columns if c not in df.columns])
            df = pd.concat([df, bhav_aligned], ignore_index=True, sort=False)
        else:
            df = bhav_df.copy()

        df = df.drop_duplicates(subset=["Ticker", "Date"], keep="last")
        logger.info(f"✅ Overlaid NSE Bhavcopy EOD prices for {len(bhav_df)} .NS ticker(s) ({bhav_date_str}).")

    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df[df["Date"].notna() & df["Close"].notna() & (df["Close"] > 0)].copy()
    df = df.sort_values(["Ticker", "Date"]).drop_duplicates(subset=["Ticker", "Date"], keep="last")
    df["Symbol"] = df["Ticker"].astype(str).str.replace(".NS", "", regex=False)

    # --- Repair any unadjusted corporate-action split/bonus gaps before EMAs ---
    df = sanitize_unadjusted_splits(df)

    # --- Technical indicators & structural features ---
    df = compute_technical_features(df)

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

    conn = None
    try:
        conn = sqlite3.connect(db_path)
        # Read the latest STOCK_DETAILS snapshot across all exchanges, preferring BOTH/NSE over BSE
        stock_details = pd.read_sql(
            "SELECT * FROM STOCK_DETAILS WHERE UPDATE_DATE = (SELECT MAX(UPDATE_DATE) FROM STOCK_DETAILS);",
            conn,
        )

        # Take the latest available non-null positive Close row per Symbol
        df_latest = stock_df_latest.copy() if stock_df_latest is not None else pd.DataFrame()
        if not df_latest.empty:
            df_latest["Close"] = pd.to_numeric(df_latest["Close"], errors="coerce")
            df_latest = df_latest[df_latest["Close"].notna() & (df_latest["Close"] > 0)].copy()
            df_latest["Date"] = pd.to_datetime(df_latest["Date"], errors="coerce")
            df_latest["_sym_upper"] = df_latest["Symbol"].astype(str).str.strip().str.upper()
            df_latest = (
                df_latest.sort_values("Date")
                .groupby("_sym_upper", as_index=False)
                .last()
            )
        else:
            df_latest = pd.DataFrame(columns=["_sym_upper", "Date", "Close"])

        stock_details["_sym_upper"] = stock_details["SYMBOL"].astype(str).str.strip().str.upper()
        ex_prio = {"BOTH": 0, "NSE": 1, "BSE": 2}
        stock_details["_ex_prio"] = stock_details["EXCHANGE"].astype(str).str.strip().str.upper().map(ex_prio).fillna(3)
        stock_details = stock_details.sort_values("_ex_prio").drop_duplicates(subset=["_sym_upper"])

        # Join the latest stock prices and stamp exact IST fetch timestamp
        fetched_at_ist = datetime.datetime.now(
            datetime.timezone(datetime.timedelta(hours=5, minutes=30))
        ).strftime("%Y-%m-%dT%H:%M:00+05:30")
        joined_df = pd.merge(stock_details, df_latest, on="_sym_upper", how="inner")
        base_cols = ['ISIN_NUMBER', 'SYMBOL', 'EXCHANGE', 'Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        present_tech = [c for c in extra_tech_cols if c in joined_df.columns]
        joined_df = joined_df[base_cols + present_tech].copy()
        joined_df['Date'] = pd.to_datetime(joined_df['Date'], errors='coerce').dt.strftime('%Y-%m-%d %H:%M:%S')
        joined_df['UPDATE_DATE'] = fetched_at_ist
        joined_df = joined_df[joined_df['Close'].notna()].drop_duplicates(subset=['SYMBOL'])

        deliv_map, mto_date_str = ({}, None)
        if include_delivery:
            deliv_map, mto_date_str = fetch_latest_nse_delivery_with_date()

        # Preserve last known prices & delivery EMA state for symbols not in the current batch
        try:
            existing_df = pd.read_sql("SELECT * FROM STOCK_PRICES;", conn)
        except Exception:
            existing_df = pd.DataFrame()

        if not existing_df.empty:
            deliv_state_cols = [
                "Delivery_Pct", "Deliv_EMA5", "Deliv_EMA20", "Deliv_EMA50",
                "Deliv_Spike", "Deliv_Days", "Deliv_Updated_Date",
            ]
            existing_df["_sym_upper"] = existing_df["SYMBOL"].astype(str).str.strip().str.upper()
            joined_df["_sym_upper"] = joined_df["SYMBOL"].astype(str).str.strip().str.upper()
            present_dcols = [c for c in deliv_state_cols if c in existing_df.columns]
            if present_dcols and not joined_df.empty:
                state_lookup = existing_df[["_sym_upper"] + present_dcols].drop_duplicates(subset=["_sym_upper"], keep="last")
                joined_df = joined_df.merge(state_lookup, on="_sym_upper", how="left")

            # Date-monotonicity guard: never let an older bar overwrite a newer existing Date
            existing_df["_dt_sort"] = pd.to_datetime(existing_df["Date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
            existing_df["_src_prio"] = 0
            joined_df["_dt_sort"] = pd.to_datetime(joined_df["Date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
            joined_df["_src_prio"] = 1

            merged_df = pd.concat([existing_df, joined_df], ignore_index=True, sort=False)
            merged_df = (
                merged_df.sort_values(["_sym_upper", "_dt_sort", "_src_prio"])
                .drop_duplicates(subset=["_sym_upper"], keep="last")
                .drop(columns=["_sym_upper", "_dt_sort", "_src_prio"])
                .reset_index(drop=True)
            )
        else:
            merged_df = joined_df.reset_index(drop=True)

        if include_delivery and deliv_map and mto_date_str:
            merged_df = apply_incremental_delivery_ema(merged_df, deliv_map, mto_date_str)

        merged_dt_str = pd.to_datetime(merged_df["Date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
        latest_merged_dt = merged_dt_str[merged_dt_str != ""].max() if (merged_dt_str != "").any() else "N/A"
        at_latest_cnt = int((merged_dt_str == latest_merged_dt).sum()) if latest_merged_dt != "N/A" else 0
        older_cnt = int(len(merged_df) - at_latest_cnt)

        merged_df.to_sql("STOCK_PRICES", conn, if_exists="replace", index=False)
        logger.info(
            f"✅ STOCK_PRICES table updated successfully "
            f"({at_latest_cnt} at {latest_merged_dt}, {older_cnt} older, {len(merged_df)} total symbols)."
        )
    except Exception as e:
        logger.error(f"Error updating STOCK_PRICES: {e}")
        raise
    finally:
        if conn is not None:
            conn.close()

    logger.info(f"📊 STOCK_PRICES table updated for : {latest_merged_dt}")