"""Export lightweight static JSON payloads for the GitHub Pages frontend.

Reads ``data/stocks.db`` and writes:
- ``docs/data/web_core.json``: Recommendations, prices, Kite tokens, and audit/perf summaries.
- ``docs/data/web_signals.json``: All Signals (2025-01-01 onwards) for lazy loading.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "stocks.db"
OUT_DIR = ROOT_DIR / "docs" / "data"
SIGNALS_MIN_DATE = "2025-01-01"
IST = timezone(timedelta(hours=5, minutes=30))

QUERY_RECOMMENDATIONS = """
SELECT
  Priority_Rank,
  Symbol,
  Company_Name AS 'Company Name',
  Signal_Type AS 'Signal Type',
  DATE(Signal_Date) AS 'Signal Date',
  Days_Since_Signal,
  Signal_Price AS 'Signal Price',
  Entry_Zone_Low,
  Entry_Zone_High,
  EMA20_Price,
  Pct_Above_EMA20,
  Climax_Warning,
  Sequence_Tag,
  Current_Price AS 'Current Price',
  Return_Since_Signal_Pct AS 'Return %',
  Best_Horizon,
  Confidence_Score AS 'Score',
  Action,
  Trade_Status,
  Target1_Price,
  Expected_Profit_Pct,
  Stop_Loss_Price,
  Expected_Loss_Pct,
  Trail_Stop_Pct,
  RR_Ratio,
  Max_Hold_Days,
  Expected_Net_Return_Pct,
  Prob_Profit_Pct,
  Position_Size_Hint,
  Score_1M,
  Score_3M,
  Score_6M,
  Action_1M,
  Action_3M,
  Action_6M,
  Status_1M,
  Status_3M,
  Status_6M,
  Target1_1M,
  Target1_3M,
  Target1_6M,
  SL_1M,
  SL_3M,
  SL_6M,
  Exp_Net_1M,
  Exp_Net_3M,
  Exp_Net_6M,
  Prior_Signals_Count,
  Market_Breadth_Regime,
  Breadth_WR_1M_Pct,
  Stage2_Trend,
  Pct_From_52WH,
  VCR_10_50,
  Live_RSI50,
  AD_Trend_Up,
  Delivery_Pct,
  Archetype_Match,
  Hist_Win_Rate_1M_Pct AS 'Hist 1M Win %',
  Rationale
FROM SIGNAL_RECOMMENDATIONS
ORDER BY Confidence_Score DESC, Signal_Date DESC
"""

QUERY_SIGNAL_PERFORMANCE_SUMMARY = """
SELECT
  Signal_Type,
  Horizon,
  Matured_Signals,
  Win_Rate_Pct,
  Avg_Return_Pct,
  Median_Return_Pct,
  Med_Max_Gain_Pct,
  Win_P25_DD_Pct,
  Med_Days_To_Peak,
  Net_Expectancy_Pct,
  Profit_Factor
FROM SIGNAL_PERFORMANCE_SUMMARY
ORDER BY Signal_Type, Horizon
"""

QUERY_MODEL_PERFORMANCE_LOG = """
SELECT
  Horizon,
  Tier,
  OOS_Signals,
  Win_Rate_Pct,
  Net_Expectancy_Pct,
  Profit_Factor,
  Avg_Win_Pct,
  Avg_Loss_Pct
FROM MODEL_PERFORMANCE_LOG
ORDER BY Horizon, Tier
"""

QUERY_MARKET_PULSE = """
SELECT
  Index_Name,
  Ticker,
  Category,
  As_Of_Date,
  Close,
  Ret_1W_Pct,
  Ret_1M_Pct,
  Ret_3M_Pct,
  Ret_6M_Pct,
  Pct_Vs_EMA50,
  Pct_Vs_EMA200,
  Trend,
  RS_1M_Vs_Nifty500,
  RS_3M_Vs_Nifty500,
  Verdict
FROM MARKET_PULSE
ORDER BY CASE Category WHEN 'BROAD' THEN 0 WHEN 'CAP_TIER' THEN 1 ELSE 2 END, RS_3M_Vs_Nifty500 DESC
"""

QUERY_SIGNAL_ACCUMULATION_2025 = f"""
SELECT DISTINCT
  A.Symbol,
  COALESCE(B.COMPANY_NAME, A.Symbol) AS 'Company Name',
  A.Signal_Type AS 'Signal Type',
  DATE(A.Signal_date) AS 'Signal Date',
  CAST(ROUND(A.Updated_Signal_Price,0) AS INTEGER) AS 'Signal Price',
  CAST(ROUND(A.current_price,0) AS INTEGER) AS 'Current Price',
  CAST(ROUND(A.ret_sinceSignal,0) AS INTEGER) || '%' AS 'Current Return %',
  CAST(ROUND(A.ret_1w_max,0) AS INTEGER) || '%' AS '1W Best %',
  CAST(ROUND(A.ret_1m_max,0) AS INTEGER) || '%' AS '1M Best %',
  CAST(ROUND(A.ret_3m_max,0) AS INTEGER) || '%' AS '3M Best %',
  CAST(ROUND(A.ret_6m_max,0) AS INTEGER) || '%' AS '6M Best %',
  CAST(ROUND(A.ret_sinceSignal_max,0) AS INTEGER) || '%' AS 'Max Return %',
  CAST(ROUND(A.ret_sinceSignal_dd,0) AS INTEGER) || '%' AS 'Max Drawdown %',
  coalesce(A.ret_1y_time_to_peak, A.ret_3m_time_to_peak, A.ret_1m_time_to_peak,
  A.ret_2w_time_to_peak, A.ret_1w_time_to_peak) AS 'Days to Peak',
  CAST(ROUND(coalesce(A.ret_1y_peak_to_end, A.ret_3m_peak_to_end, A.ret_1m_peak_to_end,
  A.ret_2w_peak_to_end, A.ret_1w_peak_to_end),0) AS INTEGER) || '%' AS 'Change From Peak %'
FROM SIGNAL_RETURNS AS A
LEFT JOIN (
  SELECT UPPER(TRIM(SYMBOL)) AS SYM_KEY, COMPANY_NAME
  FROM (
    SELECT SYMBOL, COMPANY_NAME,
      ROW_NUMBER() OVER (
        PARTITION BY UPPER(TRIM(SYMBOL))
        ORDER BY UPDATE_DATE DESC,
                 CASE UPPER(TRIM(EXCHANGE)) WHEN 'BOTH' THEN 0 WHEN 'NSE' THEN 1 ELSE 2 END ASC
      ) AS rn
    FROM STOCK_DETAILS
  )
  WHERE rn = 1
) AS B
  ON UPPER(TRIM(A.Symbol)) = B.SYM_KEY
WHERE DATE(A.Signal_date) >= '{SIGNALS_MIN_DATE}'
ORDER BY DATE(A.Signal_date) DESC, A.Signal_Rank ASC
"""


def _build_recommendations_query(cur: sqlite3.Cursor) -> str:
    cols = {
        r[1]
        for r in cur.execute("PRAGMA table_info(SIGNAL_RECOMMENDATIONS)").fetchall()
    }
    deliv_selects = []
    for dcol in ("Deliv_EMA5", "Deliv_EMA20", "Deliv_EMA50", "Deliv_Spike"):
        if not cols or dcol in cols:
            deliv_selects.append(f"  {dcol},")
        else:
            deliv_selects.append(f"  NULL AS {dcol},")
    return QUERY_RECOMMENDATIONS.replace(
        "  Delivery_Pct,\n",
        "  Delivery_Pct,\n" + "\n".join(deliv_selects) + "\n",
    )


def _load_benchmark_series(cur: sqlite3.Cursor) -> dict | None:
    """Load forward-filled daily closes for Nifty 50 and Nifty 500 from MARKET_INDEX_HISTORY."""
    try:
        rows = cur.execute(
            """
            SELECT DATE(Date) AS dt, Index_Name, Close
            FROM MARKET_INDEX_HISTORY
            WHERE Index_Name IN ('Nifty 50', 'Nifty 500') AND Close IS NOT NULL
            ORDER BY dt ASC
            """
        ).fetchall()
    except sqlite3.Error as exc:
        print(f"Warning: MARKET_INDEX_HISTORY benchmarkSeries skipped ({exc})")
        return None
    if not rows:
        return None

    by_date: dict[str, dict[str, float]] = {}
    for dt, name, close in rows:
        if not dt or close is None:
            continue
        by_date.setdefault(str(dt), {})[str(name)] = round(float(close), 1)

    dates = sorted(by_date.keys())
    n50_list: list[float | None] = []
    n500_list: list[float | None] = []
    last50: float | None = None
    last500: float | None = None
    for d in dates:
        rec = by_date[d]
        if "Nifty 50" in rec:
            last50 = rec["Nifty 50"]
        if "Nifty 500" in rec:
            last500 = rec["Nifty 500"]
        n50_list.append(last50)
        n500_list.append(last500)

    return {
        "dates": dates,
        "Nifty 50": n50_list,
        "Nifty 500": n500_list,
    }


def _load_sectors_map(cur: sqlite3.Cursor) -> dict:
    """Load compact {SYMBOL: [SECTOR, PULSE_INDEX]} from STOCK_DETAILS."""
    cols = {
        r[1] for r in cur.execute("PRAGMA table_info(STOCK_DETAILS)").fetchall()
    }
    if "SECTOR" not in cols:
        return {}
    has_pi = "PULSE_INDEX" in cols
    pi_expr = "PULSE_INDEX" if has_pi else "NULL"
    try:
        rows = cur.execute(
            f"""
            SELECT sym, SECTOR, PULSE_INDEX FROM (
                SELECT UPPER(TRIM(SYMBOL)) AS sym, SECTOR, {pi_expr} AS PULSE_INDEX,
                    ROW_NUMBER() OVER (
                        PARTITION BY UPPER(TRIM(SYMBOL))
                        ORDER BY UPDATE_DATE DESC,
                                 CASE WHEN SECTOR IS NOT NULL AND SECTOR != '' THEN 0 ELSE 1 END ASC,
                                 CASE UPPER(TRIM(EXCHANGE)) WHEN 'BOTH' THEN 0 WHEN 'NSE' THEN 1 ELSE 2 END ASC
                    ) AS rn
                FROM STOCK_DETAILS
            )
            WHERE rn = 1 AND ((SECTOR IS NOT NULL AND SECTOR != '') OR (PULSE_INDEX IS NOT NULL AND PULSE_INDEX != ''))
            """
        ).fetchall()
    except sqlite3.Error as exc:
        print(f"Warning: STOCK_DETAILS sectors skipped ({exc})")
        return {}
    out = {}
    for sym, sec, pi in rows:
        if sym:
            out[str(sym)] = [sec or "", pi or ""]
    return out


def _load_fundamentals_map(cur: sqlite3.Cursor) -> dict:
    """Load compact {SYMBOL: [Capitalization, MCap_Cr_1dp, PE_int, PB_1dp, Debt_pct_int]} from STOCK_DETAILS."""
    cols = {
        r[1] for r in cur.execute("PRAGMA table_info(STOCK_DETAILS)").fetchall()
    }
    if not ({"MCap", "Capitalization", "PE", "PB", "debtToEquity"} & cols):
        return {}
    cap_expr = "Capitalization" if "Capitalization" in cols else "NULL"
    mcap_expr = "MCap" if "MCap" in cols else "NULL"
    pe_expr = "PE" if "PE" in cols else "NULL"
    pb_expr = "PB" if "PB" in cols else "NULL"
    de_expr = "debtToEquity" if "debtToEquity" in cols else "NULL"
    try:
        rows = cur.execute(
            f"""
            SELECT sym, cap, mcap, pe, pb, de FROM (
                SELECT UPPER(TRIM(SYMBOL)) AS sym,
                       {cap_expr} AS cap,
                       {mcap_expr} AS mcap,
                       {pe_expr} AS pe,
                       {pb_expr} AS pb,
                       {de_expr} AS de,
                       ROW_NUMBER() OVER (
                           PARTITION BY UPPER(TRIM(SYMBOL))
                           ORDER BY CASE WHEN {mcap_expr} IS NOT NULL THEN 0 ELSE 1 END ASC,
                                    UPDATE_DATE DESC,
                                    CASE UPPER(TRIM(EXCHANGE)) WHEN 'BOTH' THEN 0 WHEN 'NSE' THEN 1 ELSE 2 END ASC
                       ) AS rn
                FROM STOCK_DETAILS
                WHERE SYMBOL IS NOT NULL AND TRIM(SYMBOL) != ''
            )
            WHERE rn = 1 AND (cap IS NOT NULL OR mcap IS NOT NULL OR pe IS NOT NULL OR pb IS NOT NULL OR de IS NOT NULL)
            """
        ).fetchall()
    except sqlite3.Error as exc:
        print(f"Warning: STOCK_DETAILS fundamentals skipped ({exc})")
        return {}

    import math

    out = {}
    for sym, cap, mcap, pe, pb, de in rows:
        if not sym:
            continue
        cap_s = str(cap).strip() if cap else ""
        mcap_v = None
        if mcap is not None:
            try:
                f = float(mcap)
                if math.isfinite(f) and f > 0:
                    mcap_v = round(f, 1)
            except (TypeError, ValueError):
                pass
        pe_v = None
        if pe is not None:
            try:
                f = float(pe)
                if math.isfinite(f) and f > 0:
                    pe_v = int(round(f))
            except (TypeError, ValueError):
                pass
        pb_v = None
        if pb is not None:
            try:
                f = float(pb)
                if math.isfinite(f) and f > 0:
                    pb_v = round(f, 1)
            except (TypeError, ValueError):
                pass
        debt_pct_v = None
        if de is not None:
            try:
                f = float(de)
                if math.isfinite(f) and f >= 0:
                    debt_pct_v = int(round(f * 100.0))
            except (TypeError, ValueError):
                pass
        if cap_s or mcap_v is not None or pe_v is not None or pb_v is not None or debt_pct_v is not None:
            out[str(sym)] = [cap_s, mcap_v, pe_v, pb_v, debt_pct_v]
    return out


def _load_guardrails_map(cur: sqlite3.Cursor) -> dict:
    """Load flagged-only {SYMBOL: [surveillance_or_None, price_band_or_None]} from STOCK_DETAILS.

    Only emits symbols with an active SURVEILLANCE tag or tight PRICE_BAND <= 5 to keep JSON tiny.
    """
    cols = {
        r[1] for r in cur.execute("PRAGMA table_info(STOCK_DETAILS)").fetchall()
    }
    if not ({"SURVEILLANCE", "PRICE_BAND"} & cols):
        return {}
    surv_expr = "SURVEILLANCE" if "SURVEILLANCE" in cols else "NULL"
    band_expr = "PRICE_BAND" if "PRICE_BAND" in cols else "NULL"
    try:
        rows = cur.execute(
            f"""
            SELECT sym, surv, band FROM (
                SELECT UPPER(TRIM(SYMBOL)) AS sym,
                       {surv_expr} AS surv,
                       {band_expr} AS band,
                       ROW_NUMBER() OVER (
                           PARTITION BY UPPER(TRIM(SYMBOL))
                           ORDER BY CASE WHEN ({surv_expr} IS NOT NULL AND TRIM({surv_expr}) != '') OR {band_expr} IS NOT NULL THEN 0 ELSE 1 END ASC,
                                    UPDATE_DATE DESC,
                                    CASE UPPER(TRIM(EXCHANGE)) WHEN 'BOTH' THEN 0 WHEN 'NSE' THEN 1 ELSE 2 END ASC
                       ) AS rn
                FROM STOCK_DETAILS
                WHERE SYMBOL IS NOT NULL AND TRIM(SYMBOL) != ''
            )
            WHERE rn = 1 AND (
                (surv IS NOT NULL AND TRIM(surv) != '')
                OR (band IS NOT NULL AND CAST(band AS INTEGER) <= 5)
            )
            """
        ).fetchall()
    except sqlite3.Error as exc:
        print(f"Warning: STOCK_DETAILS guardrails skipped ({exc})")
        return {}

    out = {}
    for sym, surv, band in rows:
        if not sym:
            continue
        surv_s = str(surv).strip() if surv and str(surv).strip() else None
        band_v = None
        if band is not None:
            try:
                b_int = int(round(float(band)))
                if 1 <= b_int <= 25:
                    band_v = b_int
            except (TypeError, ValueError):
                pass
        if surv_s or (band_v is not None and band_v <= 5):
            out[str(sym)] = [surv_s, band_v]
    return out


def _load_technicals_map(cur: sqlite3.Cursor) -> dict:
    """Load compact live technicals + turnover from STOCK_PRICES.

    Format: {SYMBOL: [stage2_int, pct_52wh_1dp, pct_ema20_1dp, ad_ok_int, rsi50_1dp,
                      vcr_2dp, deliv_0dp, d5_0dp, d20_0dp, d50_0dp, avg_turnover_cr, vol_ratio]}
    """
    cols = {
        r[1] for r in cur.execute("PRAGMA table_info(STOCK_PRICES)").fetchall()
    }
    if not cols or "Close" not in cols:
        return {}

    def _expr(name: str) -> str:
        return f'"{name}"' if name in cols else "NULL"

    try:
        rows = cur.execute(
            f"""
            SELECT UPPER(SYMBOL),
                   Close,
                   {_expr("20ema")},
                   {_expr("Stage2_Trend")},
                   {_expr("Pct_From_52WH")},
                   {_expr("AD_OK")},
                   {_expr("RSI_50")},
                   {_expr("VCR_10_50")},
                   {_expr("Delivery_Pct")},
                   {_expr("Deliv_EMA5")},
                   {_expr("Deliv_EMA20")},
                   {_expr("Deliv_EMA50")},
                   {_expr("30dv")},
                   {_expr("7dv")}
            FROM STOCK_PRICES
            WHERE SYMBOL IS NOT NULL AND Close IS NOT NULL AND Close > 0
            """
        ).fetchall()
    except sqlite3.Error as exc:
        print(f"Warning: STOCK_PRICES technicals skipped ({exc})")
        return {}

    import math

    def _num(v):
        if v is None:
            return None
        try:
            f = float(v)
            return f if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    out = {}
    for row in rows:
        sym = row[0]
        if not sym:
            continue
        close = _num(row[1])
        ema20 = _num(row[2])
        s2 = _num(row[3])
        wh = _num(row[4])
        ad = _num(row[5])
        rsi50 = _num(row[6])
        vcr = _num(row[7])
        deliv = _num(row[8])
        d5 = _num(row[9])
        d20 = _num(row[10])
        d50 = _num(row[11])
        dv30 = _num(row[12])
        dv7 = _num(row[13])

        s2_v = int(round(s2)) if s2 is not None else None
        wh_v = round(wh, 1) if wh is not None else None
        ema20_pct = round(((close / ema20) - 1.0) * 100.0, 1) if (close and ema20 and ema20 > 0) else None
        ad_v = int(round(ad)) if ad is not None else None
        rsi50_v = round(rsi50, 1) if rsi50 is not None else None
        vcr_v = round(vcr, 2) if vcr is not None else None
        deliv_v = int(round(deliv)) if deliv is not None else None
        d5_v = int(round(d5)) if d5 is not None else None
        d20_v = int(round(d20)) if d20 is not None else None
        d50_v = int(round(d50)) if d50 is not None else None

        avg_turn_cr = None
        if close and dv30 is not None and dv30 > 0:
            raw_cr = (close * dv30) / 1e7
            avg_turn_cr = round(raw_cr, 2) if raw_cr < 1.0 else round(raw_cr, 1)
        vol_ratio = round(dv7 / dv30, 2) if (dv7 is not None and dv7 >= 0 and dv30 is not None and dv30 > 0) else None

        arr = [s2_v, wh_v, ema20_pct, ad_v, rsi50_v, vcr_v, deliv_v, d5_v, d20_v, d50_v, avg_turn_cr, vol_ratio]
        if any(x is not None for x in arr):
            out[str(sym)] = arr
    return out


def _load_signals_2025(cur: sqlite3.Cursor) -> dict:
    """Fast equivalent of QUERY_SIGNAL_ACCUMULATION_2025 avoiding SQLite 3.28 ROW_NUMBER join loop."""
    name_map: dict[str, str] = {}
    try:
        for sym, cname in cur.execute(
            """
            SELECT sym, COMPANY_NAME FROM (
                SELECT UPPER(TRIM(SYMBOL)) AS sym, COMPANY_NAME,
                    ROW_NUMBER() OVER (
                        PARTITION BY UPPER(TRIM(SYMBOL))
                        ORDER BY UPDATE_DATE DESC,
                                 CASE UPPER(TRIM(EXCHANGE)) WHEN 'BOTH' THEN 0 WHEN 'NSE' THEN 1 ELSE 2 END ASC
                    ) AS rn
                FROM STOCK_DETAILS
            )
            WHERE rn = 1 AND COMPANY_NAME IS NOT NULL
            """
        ).fetchall():
            if sym and cname:
                name_map[str(sym)] = str(cname)
    except sqlite3.Error:
        pass

    sql = f"""
    SELECT DISTINCT
      A.Symbol,
      A.Signal_Type AS 'Signal Type',
      DATE(A.Signal_date) AS 'Signal Date',
      CAST(ROUND(A.Updated_Signal_Price,0) AS INTEGER) AS 'Signal Price',
      CAST(ROUND(A.current_price,0) AS INTEGER) AS 'Current Price',
      CAST(ROUND(A.ret_sinceSignal,0) AS INTEGER) || '%' AS 'Current Return %',
      CAST(ROUND(A.ret_1w_max,0) AS INTEGER) || '%' AS '1W Best %',
      CAST(ROUND(A.ret_1m_max,0) AS INTEGER) || '%' AS '1M Best %',
      CAST(ROUND(A.ret_3m_max,0) AS INTEGER) || '%' AS '3M Best %',
      CAST(ROUND(A.ret_6m_max,0) AS INTEGER) || '%' AS '6M Best %',
      CAST(ROUND(A.ret_sinceSignal_max,0) AS INTEGER) || '%' AS 'Max Return %',
      CAST(ROUND(A.ret_sinceSignal_dd,0) AS INTEGER) || '%' AS 'Max Drawdown %',
      coalesce(A.ret_1y_time_to_peak, A.ret_3m_time_to_peak, A.ret_1m_time_to_peak,
      A.ret_2w_time_to_peak, A.ret_1w_time_to_peak) AS 'Days to Peak',
      CAST(ROUND(coalesce(A.ret_1y_peak_to_end, A.ret_3m_peak_to_end, A.ret_1m_peak_to_end,
      A.ret_2w_peak_to_end, A.ret_1w_peak_to_end),0) AS INTEGER) || '%' AS 'Change From Peak %'
    FROM SIGNAL_RETURNS AS A
    WHERE DATE(A.Signal_date) >= '{SIGNALS_MIN_DATE}'
    ORDER BY DATE(A.Signal_date) DESC, A.Signal_Rank ASC
    """
    try:
        cur.execute(sql)
        raw_rows = cur.fetchall()
    except sqlite3.Error as exc:
        print(f"Warning: signals query skipped ({exc})")
        return {"cols": [], "rows": []}

    cols = [
        "Symbol", "Company Name", "Signal Type", "Signal Date", "Signal Price",
        "Current Price", "Current Return %", "1W Best %", "1M Best %", "3M Best %",
        "6M Best %", "Max Return %", "Max Drawdown %", "Days to Peak", "Change From Peak %",
    ]
    rows = []
    seen = set()
    for r in raw_rows:
        sym = r[0]
        sym_key = str(sym or "").strip().upper()
        cname = name_map.get(sym_key, sym)
        row_tuple = (sym, cname) + tuple(r[1:])
        if row_tuple in seen:
            continue
        seen.add(row_tuple)
        rows.append(list(row_tuple))
    return {"cols": cols, "rows": rows}


def _pack_query(cur: sqlite3.Cursor, sql: str) -> dict:
    try:
        cur.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = [list(r) for r in cur.fetchall()]
        return {"cols": cols, "rows": rows}
    except sqlite3.Error as exc:
        print(f"Warning: query skipped ({exc})")
        return {"cols": [], "rows": []}


def _get_last_updated(cur: sqlite3.Cursor) -> str | None:
    for sql in (
        "SELECT MAX(DATE(Date)) FROM STOCK_PRICES",
        "SELECT MAX(DATE(Signal_Date)) FROM SIGNAL_RECOMMENDATIONS",
    ):
        try:
            row = cur.execute(sql).fetchone()
            if row and row[0]:
                return str(row[0])
        except sqlite3.Error:
            continue
    return None


def _get_price_fetched_at(cur: sqlite3.Cursor, last_updated: str | None) -> str | None:
    """Return the latest recorded STOCK_PRICES.UPDATE_DATE for the latest bar date."""
    queries = []
    if last_updated:
        queries.append(
            (
                "SELECT MAX(UPDATE_DATE) FROM STOCK_PRICES WHERE DATE(Date) = ? AND UPDATE_DATE IS NOT NULL",
                (str(last_updated)[:10],),
            )
        )
    queries.append(
        ("SELECT MAX(UPDATE_DATE) FROM STOCK_PRICES WHERE UPDATE_DATE IS NOT NULL", ())
    )
    for sql, params in queries:
        try:
            row = cur.execute(sql, params).fetchone()
            if row and row[0]:
                val = str(row[0]).strip()
                if val:
                    return val
        except sqlite3.Error:
            continue
    return None


def _get_last_updated_at_ist(
    last_updated: str | None,
    fetched_at: str | None = None,
) -> str | None:
    """Return ISO-8601 IST timestamp representing when market price data is as of.

    - Uses the recorded STOCK_PRICES.UPDATE_DATE fetch timestamp when it falls on
      the same trading date before 15:30 IST (intraday fetch).
    - Otherwise (at/after 15:30 IST, prior trading day, or legacy plain YYYY-MM-DD),
      uses 15:30 IST market close time.
    """
    if not last_updated:
        return None
    date_str = str(last_updated)[:10]
    if fetched_at:
        raw = str(fetched_at).strip()
        if "T" in raw or (" " in raw and ":" in raw):
            try:
                dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                dt_ist = dt.replace(tzinfo=IST) if dt.tzinfo is None else dt.astimezone(IST)
                if dt_ist.strftime("%Y-%m-%d") == date_str and (dt_ist.hour, dt_ist.minute) < (15, 30):
                    return dt_ist.strftime("%Y-%m-%dT%H:%M:00+05:30")
            except ValueError:
                pass
    return f"{date_str}T15:30:00+05:30"


def _write_compact_json(path: Path, payload: dict) -> tuple[int, int]:
    raw_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    path.write_bytes(raw_bytes)
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9)
    return len(raw_bytes), len(gz_bytes)


def export_web_data(db_path: Path = DB_PATH, out_dir: Path = OUT_DIR) -> None:
    """Export web_core.json and web_signals.json from the SQLite database."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        last_updated = _get_last_updated(cur)
        fetched_at = _get_price_fetched_at(cur, last_updated)

        prices: dict[str, float] = {}
        try:
            for sym, close in cur.execute(
                "SELECT UPPER(SYMBOL), Close FROM STOCK_PRICES WHERE Close IS NOT NULL"
            ).fetchall():
                if sym:
                    prices[str(sym)] = round(float(close), 2)
        except sqlite3.Error as exc:
            print(f"Warning: STOCK_PRICES skipped ({exc})")

        kite_tokens: dict[str, str | int] = {}
        try:
            for sym, tok in cur.execute(
                "SELECT UPPER(Symbol), Instrument_Token FROM KITE_TOKENS "
                "WHERE Symbol IS NOT NULL AND Instrument_Token IS NOT NULL"
            ).fetchall():
                if sym:
                    kite_tokens[str(sym)] = tok
        except sqlite3.Error as exc:
            print(f"Warning: KITE_TOKENS skipped ({exc})")

        recs = _pack_query(cur, _build_recommendations_query(cur))
        perf_summary = _pack_query(cur, QUERY_SIGNAL_PERFORMANCE_SUMMARY)
        model_audit = _pack_query(cur, QUERY_MODEL_PERFORMANCE_LOG)
        market_pulse = _pack_query(cur, QUERY_MARKET_PULSE)
        benchmark_series = _load_benchmark_series(cur)
        sectors_map = _load_sectors_map(cur)
        fundamentals_map = _load_fundamentals_map(cur)
        guardrails_map = _load_guardrails_map(cur)
        technicals_map = _load_technicals_map(cur)
        signals = _load_signals_2025(cur)
    finally:
        conn.close()

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    last_updated_at = _get_last_updated_at_ist(last_updated, fetched_at)

    core_payload = {
        "version": 1,
        "generatedAt": generated_at,
        "lastUpdated": last_updated,
        "lastUpdatedAt": last_updated_at,
        "prices": prices,
        "kiteTokens": kite_tokens,
        "sectors": sectors_map,
        "fundamentals": fundamentals_map,
        "guardrails": guardrails_map,
        "technicals": technicals_map,
        "recommendations": recs,
        "perfSummary": perf_summary,
        "modelAudit": model_audit,
        "marketPulse": market_pulse,
        "benchmarkSeries": benchmark_series,
    }
    signals_payload = {
        "version": 1,
        "minDate": SIGNALS_MIN_DATE,
        "lastUpdated": last_updated,
        "lastUpdatedAt": last_updated_at,
        "signals": signals,
    }

    core_raw, core_gz = _write_compact_json(out_dir / "web_core.json", core_payload)
    sig_raw, sig_gz = _write_compact_json(out_dir / "web_signals.json", signals_payload)

    print(
        f"Exported web_core.json: {len(recs['rows'])} recs, {len(prices)} prices, "
        f"{len(kite_tokens)} kite tokens | raw={core_raw / 1024:.1f} KB, gzip={core_gz / 1024:.1f} KB"
    )
    print(
        f"Exported web_signals.json ({SIGNALS_MIN_DATE}+): {len(signals['rows'])} rows | "
        f"raw={sig_raw / 1024:.1f} KB, gzip={sig_gz / 1024:.1f} KB"
    )


if __name__ == "__main__":
    export_web_data()
