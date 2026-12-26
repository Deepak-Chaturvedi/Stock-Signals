import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_NEWS_JSON_PATH = Path(__file__).resolve().parent.parent / "docs" / "data" / "web_news.json"
NEWS_CAT_BITS = {
    "RESULTS": 1,
    "ORDER": 2,
    "DIVIDEND": 4,
    "DEAL": 8,
    "RISK": 16,
}

# ============================================================
# CONFIG
# ============================================================

HORIZONS = {
    "ret_1w": 7,
    "ret_2w": 14,
    "ret_1m": 30,
    "ret_3m": 90,
    "ret_6m": 180,
    "ret_1y": 365,
}

STRUCTURAL_COLS = (
    "Stage2_Trend",
    "Pct_From_52WH",
    "VCR_10_50",
    "Prior_12M_Ret",
    "AD_OK",
    "CMF_60",
    "UD_Vol_50",
    "Eff_20",
    "RSI21_Cool",
)

DELIVERY_STAMP_COLS = (
    "Delivery_Pct",
    "Deliv_EMA5",
    "Deliv_EMA20",
    "Deliv_EMA50",
    "Deliv_Spike",
)

# 42 strictly derivable/duplicate columns across fixed horizons (ret_1w..ret_1y).
# Zero information loss: exact prices/dates derive from Updated_Signal_Price, Signal_date,
# ret_*, ret_*_max, ret_*_dd, ret_*_time_to_peak, and ret_*_time_to_dd.
# ret_sinceSignal* columns (including ret_sinceSignal_max_price & ret_sinceSignal_perc) are kept.
REDUNDANT_RETURN_COLS = tuple(
    col
    for h in HORIZONS.keys()
    for col in (
        f"{h}_perc",
        f"{h}_price",
        f"{h}_date",
        f"{h}_max_price",
        f"{h}_max_date",
        f"{h}_dd_price",
        f"{h}_dd_date",
    )
)

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_signals_from_db(conn):
    """Load accumulation and EMA signals from the SQLite database."""
    cols = [r[1] for r in conn.execute("PRAGMA table_info(SIGNAL_ACCUMULATION_STEADY)").fetchall()]
    acc_signal_type = "COALESCE(Signal_Stage, 'Accumulation')" if "Signal_Stage" in cols else "'Accumulation'"

    signals_query = f"""
        WITH GET_SIGNALS AS (
            SELECT DISTINCT Symbol, DATE(Date) AS Signal_date, 
            {acc_signal_type} AS Signal_Type, 
            Close AS Signal_Price ,
            row_number() OVER (PARTITION BY DATE(Date) ORDER BY Date,Avg_Volume_Spike DESC, 
            AD_Slope desc) as Signal_Rank
            FROM SIGNAL_ACCUMULATION_STEADY 
            WHERE DATE(Date) >='2022-01-01'

            UNION ALL

            SELECT DISTINCT Symbol, DATE(date_2) AS Signal_date, 
                signal_2 AS Signal_Type, 
                Price_2 AS Signal_Price ,
                row_number() OVER (PARTITION BY DATE(date_2) ORDER BY 
                upFrom52wlow DESC, Vol2 DESC, DATE(Date_1) DESC , Vol1 DESC)
                        as Signal_Rank

            FROM SIGNAL_EMA_CROSS
            WHERE DATE(date_2) >='2022-01-01'
            -- order by   Signal_date DESC, Signal_Rank ASC
        )
        SELECT A.* , B.UPDATE_DATE, B.Close AS current_price, b.Date as current_date
        FROM GET_SIGNALS AS A 
        LEFT JOIN STOCK_PRICES AS B
        ON upper(A.Symbol) = upper(B.Symbol)
        order by   Signal_date DESC, Signal_Rank ASC
    """
    df = pd.read_sql_query(signals_query, conn)
    print(f"✅ Total signals Present: {df.shape[0]}")
    return df

def merge_signals_with_prices(signals_df, stock_df):
    """Join signal data with stock prices to get post-signal price evolution."""
    
    # ✅ FIX: Flatten MultiIndex columns if yfinance returned them
    if isinstance(stock_df.columns, pd.MultiIndex):
        stock_df = stock_df.copy()
        stock_df.columns = [col[0] if col[1] == '' else col[0] for col in stock_df.columns]
    
    keep_cols = ["Symbol", "Date", "Close"]
    if "20ema" in stock_df.columns:
        keep_cols.append("20ema")
    format_stock_df = stock_df[keep_cols].copy()
    format_stock_df["Close"] = pd.to_numeric(format_stock_df["Close"], errors="coerce")
    format_stock_df = format_stock_df[format_stock_df["Close"].notna() & (format_stock_df["Close"] > 0)].copy()
    format_stock_df["Date"] = pd.to_datetime(format_stock_df["Date"])

    # ✅ FIX: Ensure Signal_Price is numeric before merge
    signals_df["Signal_Price"] = pd.to_numeric(signals_df["Signal_Price"], errors="coerce")

    merged = pd.merge(signals_df, format_stock_df, on="Symbol", how="inner")
    out_cols = ["Symbol", "Signal_date", "Signal_Type", "Signal_Price", "Signal_Rank", "Date", "Close"]
    if "20ema" in merged.columns:
        out_cols.append("20ema")
    merged = merged[out_cols]
    
    # ✅ FIX: Drop rows where Signal_Price is NaN before any calculations
    merged = merged.dropna(subset=["Signal_Price"])
    merged = merged[merged["Date"] >= pd.to_datetime(merged["Signal_date"])]
    merged = merged.sort_values(
        by=["Symbol", "Signal_Type", "Signal_date", "Date"],
        ascending=[True, True, False, False],
    )
    merged.rename(columns={"Close": "Price"}, inplace=True)

    print(f"✅ Total rows after merging signals with future prices: {merged.shape[0]}")
    return merged


def simulate_daily_exits(prices, entry_price, ema20_series=None, cost_pct=0.40):
    """
    Walk forward day-by-day on post-signal Close prices to simulate 3 real-world exit rules
    (net of round-trip transaction costs):
      1. Trail-10: -10% hard SL, ratchets up to peak * 0.90.
      2. 2-Stage: -10% hard SL; at +20% book 40%, move SL on remaining 60% to max(entry, peak * 0.90).
      3. EMA-20: -10% hard SL, exit first day Close < 20ema after day 3 (if 20ema provided).
    """
    res = {
        "sim_trail10_ret": pd.NA,
        "sim_trail10_days": pd.NA,
        "sim_2stage_ret": pd.NA,
        "sim_2stage_days": pd.NA,
        "sim_ema20_ret": pd.NA,
        "sim_ema20_days": pd.NA,
    }
    if prices is None or len(prices) == 0 or pd.isna(entry_price) or entry_price <= 0:
        return res

    # 1. Pure Trailing Stop (-10% SL, 10% trail)
    peak = entry_price
    stop = entry_price * 0.90
    exit_ret = (prices[-1] / entry_price - 1.0) * 100.0
    exit_days = len(prices)
    for d, p in enumerate(prices, start=1):
        if p <= stop:
            exit_ret = (stop / entry_price - 1.0) * 100.0
            exit_days = d
            break
        if p > peak:
            peak = p
            stop = max(stop, peak * 0.90)
    res["sim_trail10_ret"] = round(float(exit_ret - cost_pct), 2)
    res["sim_trail10_days"] = int(exit_days)

    # 2. 2-Stage Profit Lock (-10% SL, book 40% at +20%, trail 60% at max(entry, peak * 0.90))
    peak2 = entry_price
    stop2 = entry_price * 0.90
    booked_partial = False
    exit_ret2 = (prices[-1] / entry_price - 1.0) * 100.0
    exit_days2 = len(prices)
    for d, p in enumerate(prices, start=1):
        if p <= stop2:
            rem_ret = (stop2 / entry_price - 1.0) * 100.0
            exit_ret2 = (0.40 * 20.0 + 0.60 * rem_ret) if booked_partial else rem_ret
            exit_days2 = d
            break
        if not booked_partial and p >= entry_price * 1.20:
            booked_partial = True
            peak2 = max(peak2, p)
            stop2 = max(entry_price, peak2 * 0.90)
        elif p > peak2:
            peak2 = p
            if booked_partial:
                stop2 = max(entry_price, peak2 * 0.90)
        if d >= 90 and not booked_partial and (p / entry_price - 1.0) * 100.0 <= 2.0:
            exit_ret2 = (p / entry_price - 1.0) * 100.0
            exit_days2 = d
            break
    else:
        if booked_partial:
            rem_ret = (prices[-1] / entry_price - 1.0) * 100.0
            exit_ret2 = 0.40 * 20.0 + 0.60 * rem_ret
    res["sim_2stage_ret"] = round(float(exit_ret2 - cost_pct), 2)
    res["sim_2stage_days"] = int(exit_days2)

    # 3. 20-EMA Trend Exit (-10% SL, exit on Close < 20ema after day 3)
    if ema20_series is not None and len(ema20_series) == len(prices):
        stop3 = entry_price * 0.90
        exit_ret3 = (prices[-1] / entry_price - 1.0) * 100.0
        exit_days3 = len(prices)
        for d, (p, e20) in enumerate(zip(prices, ema20_series), start=1):
            if p <= stop3:
                exit_ret3 = (stop3 / entry_price - 1.0) * 100.0
                exit_days3 = d
                break
            if d > 3 and pd.notna(e20) and p < e20:
                exit_ret3 = (p / entry_price - 1.0) * 100.0
                exit_days3 = d
                break
        res["sim_ema20_ret"] = round(float(exit_ret3 - cost_pct), 2)
        res["sim_ema20_days"] = int(exit_days3)

    return res


def compute_returns(group):
    """Compute fixed returns + max return + drawdown + quality metrics for each horizon + full-period metrics."""

    group = group.sort_values("Date").reset_index(drop=True)

    # ensure numeric
    group["Price"] = pd.to_numeric(group["Price"], errors="coerce")
    group["Updated_Signal_Price"] = pd.to_numeric(group["Updated_Signal_Price"], errors="coerce")

    sig_date = group.at[0, "Signal_date"]
    sig_price = group.at[0, "Updated_Signal_Price"]

    out = {
        "Symbol": group.at[0, "Symbol"],
        "Signal_Type": group.at[0, "Signal_Type"],
        "Signal_date": sig_date,
        "Updated_Signal_Price": sig_price,
        "Signal_Rank": group.at[0, "Signal_Rank"],
    }

    for name, days in HORIZONS.items():

        # =========================
        # 1️⃣ FIXED RETURN
        # =========================
        target = sig_date + pd.Timedelta(days=days)
        sel = group[group["Date"] >= target]

        if not sel.empty:
            row = sel.iloc[0]
            p = row["Price"]

            if pd.notna(p) and pd.notna(sig_price) and sig_price != 0:
                out[name] = round((p / sig_price - 1) * 100, 2)
            else:
                out[name] = pd.NA
        else:
            out[name] = pd.NA

        # =========================
        # 2️⃣ WINDOW METRICS
        # =========================
        end_date = sig_date + pd.Timedelta(days=days)

        window = group[
            (group["Date"] > sig_date) &
            (group["Date"] <= end_date)
        ].copy()

        window = window[window["Price"].notna()]

        if not window.empty and pd.notna(sig_price) and sig_price != 0:

            window["ret"] = window["Price"] / sig_price - 1

            # MAX RETURN
            idx_max = window["ret"].idxmax()
            row_max = window.loc[idx_max]

            max_ret = row_max["ret"]
            max_date = row_max["Date"]

            # MAX DRAWDOWN
            idx_min = window["ret"].idxmin()
            row_min = window.loc[idx_min]

            min_ret = row_min["ret"]
            min_date = row_min["Date"]

            # time metrics
            time_to_peak = (max_date - sig_date).days
            time_to_dd = (min_date - sig_date).days

            # peak to end
            end_ret = window.iloc[-1]["ret"]
            peak_to_end = end_ret - max_ret

            # % days in profit
            pct_days_profit = (window["ret"] > 0).mean()

            # volatility
            vol = window["ret"].std()

            # store
            out[f"{name}_max"] = round(max_ret * 100, 2)
            out[f"{name}_dd"] = round(min_ret * 100, 2)

            out[f"{name}_time_to_peak"] = time_to_peak
            out[f"{name}_time_to_dd"] = time_to_dd

            out[f"{name}_peak_to_end"] = round(peak_to_end * 100, 2)
            out[f"{name}_pct_days_profit"] = round(pct_days_profit, 2)
            out[f"{name}_volatility"] = round(vol, 4)

        else:
            for suffix in [
                "_max", "_dd",
                "_time_to_peak", "_time_to_dd",
                "_peak_to_end", "_pct_days_profit", "_volatility"
            ]:
                out[f"{name}{suffix}"] = pd.NA

    # =========================
    # 3️⃣ FULL PERIOD METRICS (NEW)
    # =========================
    full_window = group[group["Date"] > sig_date].copy()
    full_window = full_window[full_window["Price"].notna()]

    if not full_window.empty and pd.notna(sig_price) and sig_price != 0:

        full_window["ret"] = full_window["Price"] / sig_price - 1

        # MAX RETURN
        idx_max = full_window["ret"].idxmax()
        row_max = full_window.loc[idx_max]

        out["ret_sinceSignal_max"] = round(row_max["ret"] * 100, 2)
        out["ret_sinceSignal_max_price"] = row_max["Price"]
        out["ret_sinceSignal_max_date"] = row_max["Date"]

        # MAX DRAWDOWN
        idx_min = full_window["ret"].idxmin()
        row_min = full_window.loc[idx_min]

        out["ret_sinceSignal_dd"] = round(row_min["ret"] * 100, 2)
        out["ret_sinceSignal_dd_price"] = row_min["Price"]
        out["ret_sinceSignal_dd_date"] = row_min["Date"]

    else:
        out["ret_sinceSignal_max"] = pd.NA
        out["ret_sinceSignal_max_price"] = pd.NA
        out["ret_sinceSignal_max_date"] = pd.NaT

        out["ret_sinceSignal_dd"] = pd.NA
        out["ret_sinceSignal_dd_price"] = pd.NA
        out["ret_sinceSignal_dd_date"] = pd.NaT

    # =========================
    # 4️⃣ CURRENT RETURN (keep this)
    # =========================
    valid_prices = group[group["Price"].notna()]
    last_row = valid_prices.iloc[-1] if not valid_prices.empty else group.iloc[-1]
    last_price = pd.to_numeric(last_row["Price"], errors="coerce")

    if pd.notna(last_price) and pd.notna(sig_price) and sig_price != 0:
        out["ret_sinceSignal"] = round((last_price / sig_price - 1) * 100, 2)
    else:
        out["ret_sinceSignal"] = pd.NA

    out["current_price"] = last_price
    out["current_date"] = last_row["Date"]

    # =========================
    # 5️⃣ DAILY TRAILING-STOP SIMULATOR
    # =========================
    if not full_window.empty and pd.notna(sig_price) and sig_price != 0:
        sim_prices = full_window["Price"].values.astype(float)
        sim_ema20 = pd.to_numeric(full_window["20ema"], errors="coerce").values if "20ema" in full_window.columns else None
        sim_res = simulate_daily_exits(sim_prices, float(sig_price), sim_ema20)
    else:
        sim_res = simulate_daily_exits([], sig_price)
    out.update(sim_res)

    return pd.Series(out)

def calculate_returns(merged_df):
    """Apply return computation across all signal groups.

    # """

    #  DEBUG 18mar2026
    # print("DEBUG inside calculate_returns:", merged_df.columns.tolist())
  

    merged_df["Signal_date"] = pd.to_datetime(merged_df["Signal_date"])
    merged_df["Date"] = pd.to_datetime(merged_df["Date"])
    
    # ✅ FIX: Ensure Signal_Price has no NaNs before groupby
    merged_df["Updated_Signal_Price"] = pd.to_numeric(merged_df["Updated_Signal_Price"], errors="coerce")

    # If Updated_Signal_Price is missing use Signal_Price instead for those records and then drop any remaining NaNs
    merged_df["Updated_Signal_Price"] = merged_df["Updated_Signal_Price"].fillna(
        pd.to_numeric(merged_df["Signal_Price"], errors="coerce")
    )
    merged_df = merged_df.dropna(subset=["Updated_Signal_Price"])

    returns_df = (
        merged_df.groupby(
            ["Symbol", "Signal_Type", "Signal_date", "Updated_Signal_Price", "Signal_Rank"],
            # as_index=False,
            sort=False,
            dropna=False,  # ✅ FIX: prevents KeyError on NaN keys
            group_keys=False   # ✅ ADD THIS
        )
        .apply(compute_returns)
        .reset_index(drop=True)
    )
    # print(returns_df.columns)
    print(f"✅ Total records after return calculation: {returns_df.shape[0]}")

    # Keep original Signal_Price for reference also in the final output, but use Updated_Signal_Price for all return calculations.
    #write a merge function to merge back the original Signal_Price from merged_df to returns_df based on Symbol, Signal_Type, Signal_date, Signal_Rank 


    returns_df = pd.merge(
        returns_df,
        merged_df[["Symbol", "Signal_Type", "Signal_date", "Signal_Rank", "Signal_Price"]].drop_duplicates(),
        on=["Symbol", "Signal_Type", "Signal_date", "Signal_Rank"],
        how="left"
    )

    #drop all other columns except Signal_Price after merge
    # col_order = ['Symbol', 'Signal_Type', 'Signal_date', 'Signal_Price','Updated_Signal_Price','Signal_Rank', 
    #              'ret_1w', 'ret_1w_price', 'ret_1w_date', 'ret_2w','ret_2w_price', 'ret_2w_date', 'ret_1m', 
    #              'ret_1m_price', 'ret_1m_date','ret_3m', 'ret_3m_price', 'ret_3m_date', 'ret_6m', 'ret_6m_price',
    #              'ret_6m_date', 'ret_1y', 'ret_1y_price', 'ret_1y_date','ret_sinceSignal', 'current_price', 'current_date' ]
    # returns_df = returns_df[col_order]

    # Convert numeric columns to ensure no text values
    ret_cols = [c for c in returns_df.columns if (c.startswith("ret_") or c.startswith("sim_")) and not c.endswith("_price") and not c.endswith("_date")]
    for c in ret_cols:
        returns_df[c] = pd.to_numeric(returns_df[c], errors="coerce").round(2)

    price_cols = [c for c in returns_df.columns if c.endswith("_price")]
    for c in price_cols:
        returns_df[c] = pd.to_numeric(returns_df[c], errors="coerce")

    returns_df["Updated_Signal_Price"] = pd.to_numeric(returns_df["Updated_Signal_Price"], errors="coerce")

    # ret_sinceSignal_perc (kept for compatibility; horizon *_perc duplicates are omitted)
    cur_p = pd.to_numeric(returns_df["current_price"], errors="coerce")
    usp = pd.to_numeric(returns_df["Updated_Signal_Price"], errors="coerce")
    valid = cur_p.notna() & usp.notna() & (usp != 0)
    returns_df["ret_sinceSignal_perc"] = np.where(
        valid,
        ((cur_p / usp - 1.0) * 100.0).round(2),
        np.nan,
    )

    # print(returns_df.columns)
    print(f"✅ Total records after return calculation: {returns_df.shape[0]}")

    return returns_df

def get_new_records_only(conn, new_df):
    """
    Compare new_df with existing SIGNAL_RETURNS table and return
    only records that are not already in the table.
    """
    try:
        existing = pd.read_sql_query("SELECT * FROM SIGNAL_RETURNS", conn)
        print(f"📦 Existing SIGNAL_RETURNS records: {existing.shape[0]}")
    except Exception:
        print("⚠️ No existing SIGNAL_RETURNS table found. Treating all new_df as new.")
        existing = pd.DataFrame(columns=new_df.columns)

    # Ensure consistent datetime types
    new_df['Signal_date'] = pd.to_datetime(new_df['Signal_date'])
    if not existing.empty:
        existing['Signal_date'] = pd.to_datetime(existing['Signal_date'])
        existing.sort_values(by=["Symbol", "Signal_Type", "Signal_date", "Signal_Rank","current_date"], inplace=True)
        existing = existing.drop_duplicates(subset=["Symbol", "Signal_Type", "Signal_date","Signal_Rank"], keep="last")

    # Identify new rows not in existing
    if existing.empty:
        new_records = new_df.copy()
    else:
        merged = new_df.merge(
            existing[["Symbol", "Signal_Type", "Signal_date","Signal_Rank"]],
            on=["Symbol", "Signal_Type", "Signal_date","Signal_Rank"],
            how="left",
            indicator=True
        )
        new_records = merged[merged['_merge'] == 'left_only'].drop(columns=['_merge'])
        # Keep only columns from new_df
        new_records = new_records[new_df.columns]

    print(f"✅ New unique records found: {new_records.shape[0]}")
    return new_records


# ============================================================
# Update Signal_Price for corporate actions
# ============================================================


def updated_signal_price(signals_df, stock_df):
    """Adjust Signal_Price for corporate actions- From stock_df get the price on signal date
    and call it Updated_Signal_Price. This will be used to calculate returns instead of original Signal_Price 
    """
    format_stock_df = stock_df[["Symbol", "Date", "Close"]].copy()
    format_stock_df["Date"] = pd.to_datetime(format_stock_df["Date"])

    # Ensure Signal_date is datetime
    signals_df["Signal_date"] = pd.to_datetime(signals_df["Signal_date"])

    merged = pd.merge(
        signals_df,
        format_stock_df.rename(columns={"Date": "Signal_date", "Close": "Updated_Signal_Price"}),
        on=["Symbol", "Signal_date"],
        how="left"
    )

    print(f"✅ Total signals after merging for updated Signal Price: {merged.shape[0]}")
    return merged


# ============================================================
# MAIN ENTRY POINT
# ============================================================

def _make_signal_key(df):
    return list(
        zip(
            df["Symbol"].astype(str).str.strip().str.upper(),
            df["Signal_Type"].astype(str).str.strip(),
            pd.to_datetime(df["Signal_date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna(""),
        )
    )


def _extract_split_events(stock_df):
    """Return {SYMBOL: [(split_date_str, split_factor), ...]} for Stock Splits > 0."""
    if stock_df is None or stock_df.empty or "Stock Splits" not in stock_df.columns:
        return {}
    splits = stock_df[pd.to_numeric(stock_df["Stock Splits"], errors="coerce").fillna(0) > 0].copy()
    if splits.empty:
        return {}
    splits["_sym"] = splits["Symbol"].astype(str).str.strip().str.upper()
    splits["_dt"] = pd.to_datetime(splits["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = {}
    for _, r in splits.iterrows():
        factor = float(r["Stock Splits"])
        if factor > 0 and r["_dt"]:
            out.setdefault(r["_sym"], []).append((r["_dt"], factor))
    return out


def _parse_news_dt_ist(raw: str):
    if not raw:
        return None
    s = str(raw).strip()
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.replace(tzinfo=IST) if dt.tzinfo is None else dt.astimezone(IST)
    except ValueError:
        return None


def load_news_index_for_stamping(news_path=DEFAULT_NEWS_JSON_PATH):
    """Load docs/data/web_news.json into (min_date_str, max_date_str, {SYM: [(pub_dt_ist, item), ...]})."""
    path = Path(news_path) if news_path else None
    if not path or not path.exists():
        return None, None, {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload.get("items") or []
    except Exception:
        return None, None, {}
    if not isinstance(items, list) or not items:
        return None, None, {}

    by_sym = {}
    dates = []
    for it in items:
        if not isinstance(it, dict):
            continue
        dt = _parse_news_dt_ist(it.get("p"))
        if dt is None:
            continue
        dates.append(dt.strftime("%Y-%m-%d"))
        for sym in it.get("syms") or []:
            s = str(sym or "").strip().upper()
            if s:
                by_sym.setdefault(s, []).append((dt, it))
    if not dates:
        return None, None, {}
    min_dt = min(dates)
    max_dt = max(dates)
    updated_dt = _parse_news_dt_ist(payload.get("updatedAt"))
    if updated_dt:
        u_str = updated_dt.strftime("%Y-%m-%d")
        if u_str > max_dt:
            max_dt = u_str
    return min_dt, max_dt, by_sym


def compute_signal_news_context(symbol, signal_date_str, by_sym, news_min_date, news_max_date):
    """Build compact frozen JSON News_Context strictly using items published <= Signal_date 15:30 IST.

    Returns None for signals outside the active news coverage window (preserving historical NULLs).
    """
    if not news_min_date or not signal_date_str or len(str(signal_date_str)) < 10:
        return None
    sdate = str(signal_date_str)[:10]
    if sdate < news_min_date or (news_max_date and sdate > news_max_date):
        return None
    try:
        cutoff = datetime.strptime(sdate, "%Y-%m-%d").replace(hour=15, minute=30, second=0, tzinfo=IST)
    except ValueError:
        return None

    win7_start = cutoff - timedelta(days=7)
    win14_start = cutoff - timedelta(days=14)
    sym_u = str(symbol or "").strip().upper()
    entries = by_sym.get(sym_u) or []

    n7 = 0
    days7 = set()
    tr7 = 0
    out_max = 0
    pos7 = 0
    neg7 = 0
    cat_mask = 0
    sm_buy = 0
    sm_sell = 0

    for pub_dt, it in entries:
        if pub_dt > cutoff or pub_dt < win14_start:
            continue
        cats = it.get("cat") or []
        for cname in cats:
            cat_mask |= NEWS_CAT_BITS.get(str(cname).upper(), 0)
        if it.get("k") == "filing":
            cat_mask |= 32
        sc = int(it.get("sc") or 1)
        is_tr = 1 if (it.get("tr") == 1 or sc >= 2) else 0
        if is_tr:
            cat_mask |= 64
        if "SMART_MONEY" in cats:
            side = str(it.get("side") or "").upper()
            if side == "BUY":
                sm_buy += 1
            elif side == "SELL":
                sm_sell += 1

        if pub_dt >= win7_start:
            n7 += 1
            days7.add(pub_dt.strftime("%Y-%m-%d"))
            if is_tr:
                tr7 = 1
            if sc > out_max:
                out_max = sc
            sent = it.get("sent")
            if sent == 1:
                pos7 += 1
            elif sent == -1:
                neg7 += 1

    s_score = round((pos7 - neg7) / (pos7 + neg7), 2) if (pos7 + neg7) > 0 else 0.0
    sm_net = 1 if sm_buy > sm_sell else (-1 if sm_sell > sm_buy else 0)
    payload = {
        "v": 1,
        "n7": n7,
        "d7": len(days7),
        "tr": tr7,
        "out": out_max,
        "pos": pos7,
        "neg": neg7,
        "s": s_score,
        "c": cat_mask,
        "sm": sm_net,
    }
    return json.dumps(payload, separators=(",", ":"))


def stamp_recent_news_context_in_db(db_path, news_path=DEFAULT_NEWS_JSON_PATH):
    """Non-destructively stamp News_Context on SIGNAL_RETURNS rows inside the active news window."""
    news_min, news_max, by_sym = load_news_index_for_stamping(news_path)
    if not news_min:
        return 0
    conn = sqlite3.connect(str(db_path))
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(SIGNAL_RETURNS)").fetchall()}
        if "News_Context" not in cols:
            conn.execute("ALTER TABLE SIGNAL_RETURNS ADD COLUMN News_Context TEXT")
            conn.commit()
        rows = conn.execute(
            """
            SELECT rowid, Symbol, Signal_date
            FROM SIGNAL_RETURNS
            WHERE News_Context IS NULL
              AND DATE(Signal_date) >= ?
              AND DATE(Signal_date) <= ?
            """,
            (news_min, news_max),
        ).fetchall()
        updates = []
        for rid, sym, sdate in rows:
            ctx = compute_signal_news_context(sym, sdate, by_sym, news_min, news_max)
            if ctx is not None:
                updates.append((ctx, rid))
        if updates:
            conn.executemany("UPDATE SIGNAL_RETURNS SET News_Context = ? WHERE rowid = ?", updates)
            conn.commit()
        return len(updates)
    finally:
        conn.close()


def _upsert_signal_returns(conn, signals_df, returns_df, stock_df, news_path=DEFAULT_NEWS_JSON_PATH):
    """
    Non-destructive merge of existing SIGNAL_RETURNS + newly computed returns_df + uncomputed signals:
    - Preserves all existing signals even when Yahoo Finance drops a batch.
    - Locks matured horizon columns when Signal_date < stock_df_min_date.
    - Adjusts Updated_Signal_Price if a Stock Split occurred after previous current_date.
    - Refreshes current_price & ret_sinceSignal from STOCK_PRICES for preserved rows.
    """
    try:
        existing_df = pd.read_sql_query("SELECT * FROM SIGNAL_RETURNS", conn)
    except Exception:
        existing_df = pd.DataFrame()

    sp_map = {}
    deliv_map = {}
    try:
        sp_cols = [r[1] for r in conn.execute("PRAGMA table_info(STOCK_PRICES)").fetchall()]
        present_dcols = [c for c in DELIVERY_STAMP_COLS if c in sp_cols]
        d_sql = (", " + ", ".join(f'"{c}"' for c in present_dcols)) if present_dcols else ""
        sp_df = pd.read_sql_query(
            f"SELECT UPPER(TRIM(SYMBOL)) AS _sym, Close AS _sp_close, DATE(Date) AS _sp_date{d_sql} FROM STOCK_PRICES WHERE Close IS NOT NULL",
            conn,
        ).drop_duplicates(subset=["_sym"])
        for _, r in sp_df.iterrows():
            sym_k = r["_sym"]
            dt_k = str(r["_sp_date"] or "")
            sp_map[sym_k] = (float(r["_sp_close"]), dt_k)
            if present_dcols and dt_k:
                d_vals = {c: r[c] for c in present_dcols if pd.notna(r[c])}
                if d_vals:
                    deliv_map[(sym_k, dt_k)] = d_vals
    except Exception:
        sp_map = {}
        deliv_map = {}

    split_events = _extract_split_events(stock_df)
    stock_df_min_date = None
    if stock_df is not None and not stock_df.empty and "Date" in stock_df.columns:
        min_dt = pd.to_datetime(stock_df["Date"], errors="coerce").min()
        if pd.notna(min_dt):
            stock_df_min_date = min_dt.strftime("%Y-%m-%d")

    horizon_prefixes = ("ret_1w", "ret_2w", "ret_1m", "ret_3m", "ret_6m", "ret_1y", "sim_")

    # Optional signal-day structural feature lookup from stock_df (indexed by (SYM_UPPER, YYYY-MM-DD))
    struct_lookup = {}
    if stock_df is not None and not stock_df.empty and "Date" in stock_df.columns and "Symbol" in stock_df.columns:
        present_scols = [c for c in STRUCTURAL_COLS if c in stock_df.columns]
        if present_scols:
            sdf_s = stock_df[["Symbol", "Date"] + present_scols].copy()
            sdf_s["_sym"] = sdf_s["Symbol"].astype(str).str.strip().str.upper()
            sdf_s["_dt"] = pd.to_datetime(sdf_s["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
            sdf_s = sdf_s.dropna(subset=["_dt"]).drop_duplicates(subset=["_sym", "_dt"], keep="last")
            for _, sr in sdf_s.iterrows():
                struct_lookup[(sr["_sym"], sr["_dt"])] = {c: sr[c] for c in present_scols if pd.notna(sr[c])}

    existing_by_key = {}
    if not existing_df.empty:
        existing_df = existing_df.copy()
        existing_df["_key"] = _make_signal_key(existing_df)
        existing_df = existing_df.drop_duplicates(subset=["_key"], keep="first")
        for _, row in existing_df.iterrows():
            existing_by_key[row["_key"]] = row.drop(labels=["_key"]).to_dict()

    new_by_key = {}
    if returns_df is not None and not returns_df.empty:
        rdf = returns_df.copy()
        rdf["_key"] = _make_signal_key(rdf)
        rdf = rdf.drop_duplicates(subset=["_key"], keep="first")
        for _, row in rdf.iterrows():
            new_by_key[row["_key"]] = row.drop(labels=["_key"]).to_dict()

    merged_rows = []
    refreshed_cnt = 0
    preserved_cnt = 0
    added_stub_cnt = 0

    # 1. Refresh or insert all rows computed from stock_df
    for key, new_row in new_by_key.items():
        if key in existing_by_key:
            old_row = existing_by_key[key]
            if stock_df_min_date and key[2] and key[2] < stock_df_min_date:
                for col, old_val in old_row.items():
                    if col.startswith(horizon_prefixes) and pd.notna(old_val):
                        new_row[col] = old_val
            for scol in STRUCTURAL_COLS:
                if (scol not in new_row or pd.isna(new_row.get(scol))) and pd.notna(old_row.get(scol)):
                    new_row[scol] = old_row[scol]
            if ("News_Context" not in new_row or pd.isna(new_row.get("News_Context"))) and pd.notna(old_row.get("News_Context")):
                new_row["News_Context"] = old_row["News_Context"]
        s_feats = struct_lookup.get((key[0], key[2]))
        if s_feats:
            for scol, sval in s_feats.items():
                if scol not in new_row or pd.isna(new_row.get(scol)):
                    new_row[scol] = sval
        sym = key[0]
        if sym in sp_map:
            sp_close, sp_dt = sp_map[sym]
            cur_p = pd.to_numeric(new_row.get("current_price"), errors="coerce")
            cur_dt = str(new_row.get("current_date") or "")[:10]
            if (pd.isna(cur_p) or cur_p <= 0) or (sp_dt and (not cur_dt or sp_dt > cur_dt)):
                new_row["current_price"] = sp_close
                if sp_dt:
                    new_row["current_date"] = sp_dt
                elif cur_dt:
                    new_row["current_date"] = cur_dt
                usp = new_row.get("Updated_Signal_Price")
                if usp is None or pd.isna(usp) or float(usp) <= 0:
                    usp = new_row.get("Signal_Price")
                if usp is not None and pd.notna(usp) and float(usp) > 0:
                    ret_pct = round(((sp_close - float(usp)) / float(usp)) * 100.0, 2)
                    new_row["ret_sinceSignal"] = ret_pct
                    new_row["ret_sinceSignal_perc"] = f"{round(ret_pct)}%"
        merged_rows.append(new_row)
        refreshed_cnt += 1

    # Build per-symbol inferred split/bonus ratios from adjusted rows (Signal_Price / Updated_Signal_Price >= 1.4)
    # so older preserved rows (< stock_df_min_date) that missed a split are back-adjusted idempotently.
    inferred_splits = {}
    for source_map in (new_by_key, existing_by_key):
        for k_ref, r_ref in source_map.items():
            raw_p = pd.to_numeric(r_ref.get("Signal_Price"), errors="coerce")
            upd_p = pd.to_numeric(r_ref.get("Updated_Signal_Price"), errors="coerce")
            if pd.notna(raw_p) and pd.notna(upd_p) and float(raw_p) > 0 and float(upd_p) > 0:
                ratio = float(raw_p) / float(upd_p)
                if ratio >= 1.4:
                    inferred_splits.setdefault(k_ref[0], []).append((k_ref[2], ratio))
    for sym_k in inferred_splits:
        inferred_splits[sym_k].sort(key=lambda x: x[0])

    # 2. Preserve existing rows whose stock was missing from stock_df
    for key, old_row in existing_by_key.items():
        if key in new_by_key:
            continue
        row = dict(old_row)
        sym = key[0]
        sig_dt = key[2]
        prev_cur_dt = str(row.get("current_date") or row.get("Signal_date") or "")[:10]

        def _is_unadjusted_row(r_dict):
            rp = pd.to_numeric(r_dict.get("Signal_Price"), errors="coerce")
            up = pd.to_numeric(r_dict.get("Updated_Signal_Price"), errors="coerce")
            if pd.isna(rp) or pd.isna(up) or float(rp) <= 0:
                return False
            return abs(float(up) - float(rp)) / float(rp) < 0.05

        def _divide_row_prices(r_dict, factor):
            if factor <= 0:
                return
            up = pd.to_numeric(r_dict.get("Updated_Signal_Price"), errors="coerce")
            if pd.notna(up) and float(up) > 0:
                r_dict["Updated_Signal_Price"] = float(up) / factor
            for ext_col in ("ret_sinceSignal_max_price", "ret_sinceSignal_dd_price"):
                ext_val = pd.to_numeric(r_dict.get(ext_col), errors="coerce")
                if pd.notna(ext_val) and float(ext_val) > 0:
                    r_dict[ext_col] = float(ext_val) / factor

        split_applied = False
        # Apply any Stock Split that occurred after the row's signal date (and after prev_cur_dt,
        # or on prev_cur_dt if Bhavcopy bumped current_date before Yahoo posted the split)
        if sym in split_events and row.get("Updated_Signal_Price") is not None:
            for sp_dt, factor in split_events[sym]:
                if factor > 0 and sp_dt > sig_dt:
                    if sp_dt > prev_cur_dt or (sp_dt == prev_cur_dt and _is_unadjusted_row(row)):
                        _divide_row_prices(row, factor)
                        split_applied = True

        # Cross-row split consistency: if a newer signal for the same symbol was split-adjusted
        # (Signal_Price / Updated_Signal_Price >= 1.4) while this older row is still unadjusted,
        # apply the earliest newer signal's cumulative factor idempotently.
        if not split_applied and sym in inferred_splits and _is_unadjusted_row(row):
            for ref_dt, r_factor in inferred_splits[sym]:
                if ref_dt > sig_dt and r_factor >= 1.4:
                    _divide_row_prices(row, r_factor)
                    split_applied = True
                    break

        # Refresh current_price, ret_sinceSignal & since-signal extremes from STOCK_PRICES if available
        if sym in sp_map:
            sp_close, sp_dt = sp_map[sym]
            if split_applied or not prev_cur_dt or sp_dt >= prev_cur_dt or pd.isna(row.get("current_price")):
                row["current_price"] = sp_close
                if sp_dt:
                    row["current_date"] = sp_dt
                usp = row.get("Updated_Signal_Price") or row.get("Signal_Price")
                if usp is not None and pd.notna(usp) and float(usp) > 0:
                    usp_f = float(usp)
                    ret_pct = round(((sp_close - usp_f) / usp_f) * 100.0, 2)
                    row["ret_sinceSignal"] = ret_pct
                    row["ret_sinceSignal_perc"] = f"{round(ret_pct)}%"

                    cur_max_p = pd.to_numeric(row.get("ret_sinceSignal_max_price"), errors="coerce")
                    if pd.isna(cur_max_p) or sp_close > float(cur_max_p):
                        row["ret_sinceSignal_max"] = ret_pct
                        row["ret_sinceSignal_max_price"] = sp_close
                        if sp_dt:
                            row["ret_sinceSignal_max_date"] = sp_dt
                    elif split_applied and float(cur_max_p) > 0:
                        row["ret_sinceSignal_max"] = round(((float(cur_max_p) - usp_f) / usp_f) * 100.0, 2)

                    cur_dd_p = pd.to_numeric(row.get("ret_sinceSignal_dd_price"), errors="coerce")
                    if pd.isna(cur_dd_p) or sp_close < float(cur_dd_p):
                        row["ret_sinceSignal_dd"] = ret_pct
                        row["ret_sinceSignal_dd_price"] = sp_close
                        if sp_dt:
                            row["ret_sinceSignal_dd_date"] = sp_dt
                    elif split_applied and float(cur_dd_p) > 0:
                        row["ret_sinceSignal_dd"] = round(((float(cur_dd_p) - usp_f) / usp_f) * 100.0, 2)
        elif split_applied:
            cur_p = pd.to_numeric(row.get("current_price"), errors="coerce")
            usp = pd.to_numeric(row.get("Updated_Signal_Price"), errors="coerce")
            if pd.notna(cur_p) and pd.notna(usp) and float(usp) > 0:
                ret_pct = round(((float(cur_p) - float(usp)) / float(usp)) * 100.0, 2)
                row["ret_sinceSignal"] = ret_pct
                row["ret_sinceSignal_perc"] = f"{round(ret_pct)}%"

        merged_rows.append(row)
        preserved_cnt += 1

    # 3. Ensure brand-new signals whose stock missed stock_df are not lost
    if signals_df is not None and not signals_df.empty:
        sdf = signals_df.copy()
        sdf["_key"] = _make_signal_key(sdf)
        seen_keys = set(new_by_key.keys()) | set(existing_by_key.keys())
        for _, srow in sdf.iterrows():
            key = srow["_key"]
            if key in seen_keys or not key[2]:
                continue
            seen_keys.add(key)
            sym = key[0]
            sig_p = pd.to_numeric(srow.get("Signal_Price"), errors="coerce")
            cur_p = pd.to_numeric(srow.get("current_price"), errors="coerce")
            cur_dt = str(srow.get("current_date") or "")[:10]
            if (pd.isna(cur_p) or cur_p <= 0) and sym in sp_map:
                cur_p, cur_dt = sp_map[sym]
            if pd.isna(cur_p) and pd.notna(sig_p):
                cur_p = float(sig_p)
            ret_pct = round(((float(cur_p) - float(sig_p)) / float(sig_p)) * 100.0, 2) if (pd.notna(cur_p) and pd.notna(sig_p) and float(sig_p) > 0) else 0.0
            merged_rows.append({
                "Symbol": srow.get("Symbol"),
                "Signal_Type": srow.get("Signal_Type"),
                "Signal_date": key[2],
                "Signal_Price": None if pd.isna(sig_p) else float(sig_p),
                "Updated_Signal_Price": None if pd.isna(sig_p) else float(sig_p),
                "Signal_Rank": srow.get("Signal_Rank"),
                "current_price": None if pd.isna(cur_p) else float(cur_p),
                "current_date": cur_dt or key[2],
                "ret_sinceSignal": ret_pct,
                "ret_sinceSignal_perc": f"{round(ret_pct)}%",
            })
            added_stub_cnt += 1

    if not merged_rows:
        return pd.DataFrame()

    out = pd.DataFrame(merged_rows)
    # Stamp signal-day NSE delivery metrics when Signal_date matches STOCK_PRICES Date (preserve existing values)
    if deliv_map and "Symbol" in out.columns and "Signal_date" in out.columns:
        sig_keys = list(
            zip(
                out["Symbol"].astype(str).str.strip().str.upper(),
                pd.to_datetime(out["Signal_date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna(""),
            )
        )
        for dcol in DELIVERY_STAMP_COLS:
            if dcol not in out.columns:
                out[dcol] = pd.NA
        for idx, sk in enumerate(sig_keys):
            d_vals = deliv_map.get(sk)
            if not d_vals:
                continue
            for dcol, dval in d_vals.items():
                if pd.isna(out.at[idx, dcol]):
                    out.at[idx, dcol] = dval

    # Stamp frozen point-in-time News_Context JSON on signals inside active news coverage (never overwrite existing)
    news_min, news_max, news_by_sym = load_news_index_for_stamping(news_path)
    if "News_Context" not in out.columns:
        out["News_Context"] = None
    if news_min and "Symbol" in out.columns and "Signal_date" in out.columns:
        s_dates = pd.to_datetime(out["Signal_date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
        s_syms = out["Symbol"].astype(str).str.strip().str.upper()
        for idx in range(len(out)):
            cur_val = out.at[idx, "News_Context"]
            if cur_val is not None and pd.notna(cur_val) and str(cur_val).strip():
                continue
            ctx = compute_signal_news_context(s_syms.iloc[idx], s_dates.iloc[idx], news_by_sym, news_min, news_max)
            if ctx is not None:
                out.at[idx, "News_Context"] = ctx

    # Drop strictly redundant/derivable legacy horizon columns
    drop_legacy = [c for c in REDUNDANT_RETURN_COLS if c in out.columns]
    if drop_legacy:
        out = out.drop(columns=drop_legacy)

    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
        elif out[col].dtype == "object":
            out[col] = out[col].apply(lambda x: x.strftime("%Y-%m-%d") if isinstance(x, pd.Timestamp) else x)
    if "Signal_date" in out.columns:
        out["Signal_date"] = pd.to_datetime(out["Signal_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        sort_cols = ["Signal_date", "Signal_Rank"] if "Signal_Rank" in out.columns else ["Signal_date"]
        asc = [False, True] if "Signal_Rank" in out.columns else [False]
        out = out.sort_values(by=sort_cols, ascending=asc).reset_index(drop=True)

    print(
        f"🔁 SIGNAL_RETURNS merge: {refreshed_cnt} refreshed, {preserved_cnt} preserved, "
        f"{added_stub_cnt} unpriced stubs -> {len(out)} total rows"
    )
    return out


def generate_signal_returns(db_path, stock_df):
    """
    Main function to compute and upsert signal returns without dropping historical signals.
    """
    conn = None
    try:
        conn = sqlite3.connect(db_path)

        # Step 1: Load signals from DB, adds current_date and current Price
        signals_df = load_signals_from_db(conn)
        if signals_df.empty:
            print("⚠️ No signals found in DB — skipping returns generation.")
            return True, pd.DataFrame()

        returns_df = pd.DataFrame()
        if stock_df is not None and not stock_df.empty:
            signals_to_compute = signals_df
            if "Date" in stock_df.columns:
                stock_df_min_dt = pd.to_datetime(stock_df["Date"], errors="coerce").min()
                if pd.notna(stock_df_min_dt):
                    try:
                        ex_keys_df = pd.read_sql_query(
                            "SELECT Symbol, Signal_Type, Signal_date FROM SIGNAL_RETURNS",
                            conn,
                        )
                        existing_keys = set(_make_signal_key(ex_keys_df)) if not ex_keys_df.empty else set()
                    except Exception:
                        existing_keys = set()

                    if existing_keys:
                        sig_keys = _make_signal_key(signals_df)
                        sig_dts = pd.to_datetime(signals_df["Signal_date"], errors="coerce")
                        need_compute = (sig_dts >= stock_df_min_dt) | pd.Series(
                            [k not in existing_keys for k in sig_keys],
                            index=signals_df.index,
                        )
                        skipped_matured = int((~need_compute).sum())
                        signals_to_compute = signals_df.loc[need_compute].copy()
                        print(
                            f"⚡ Skipped {skipped_matured} already-matured signals "
                            f"(< {stock_df_min_dt.strftime('%Y-%m-%d')}); "
                            f"computing {len(signals_to_compute)} active signals."
                        )

            if not signals_to_compute.empty:
                merged_df = merge_signals_with_prices(signals_to_compute, stock_df)
                if not merged_df.empty:
                    updated_signal_price_df = updated_signal_price(merged_df, stock_df)
                    if not updated_signal_price_df.empty:
                        returns_df = calculate_returns(updated_signal_price_df)

        df = _upsert_signal_returns(conn, signals_df, returns_df, stock_df)
        if not df.empty:
            try:
                df = df.where(pd.notnull(df), None)
                df.to_sql('SIGNAL_RETURNS', conn, if_exists='replace', index=False)
                conn.commit()
                print("💾 SIGNAL_RETURNS table updated successfully (non-destructive merge).")
            except Exception as e:
                conn.rollback()
                print(f"❌ Error saving to SIGNAL_RETURNS: {e}")
                raise
        else:
            print("ℹ️ No Signals — SIGNAL_RETURNS is not replaced.")

        return True, df

    except Exception as e:
        print(f"❌ Error during signal returns generation: {e}")
        return False, None

    finally:
        if conn:
            conn.close()
            print("🔒 Database connection closed.")
