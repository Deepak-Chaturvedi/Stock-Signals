# src/recommendation_engine.py

import sqlite3
import datetime
import numpy as np
import pandas as pd


def compute_historical_signal_stats(conn):
    """
    Compute empirical performance statistics from SIGNAL_RETURNS
    grouped by Signal_Type.
    """
    query = """
        SELECT
            Signal_Type,
            COUNT(*) AS total_signals,
            AVG(CASE WHEN ret_1m > 0 THEN 1.0 ELSE 0.0 END) * 100.0 AS win_rate_1m,
            AVG(CASE WHEN ret_3m > 0 THEN 1.0 ELSE 0.0 END) * 100.0 AS win_rate_3m,
            AVG(ret_1m) AS avg_ret_1m,
            AVG(ret_3m) AS avg_ret_3m,
            AVG(ret_sinceSignal_dd) AS avg_dd
        FROM SIGNAL_RETURNS
        WHERE Signal_Type IS NOT NULL
        GROUP BY Signal_Type
    """
    try:
        df = pd.read_sql_query(query, conn)
    except Exception:
        return {}

    stats = {}
    for _, row in df.iterrows():
        st = str(row["Signal_Type"]).strip()
        stats[st] = {
            "total_signals": int(row["total_signals"] or 0),
            "win_rate_1m": round(float(row["win_rate_1m"] or 50.0), 1),
            "win_rate_3m": round(float(row["win_rate_3m"] or 50.0), 1),
            "avg_ret_1m": round(float(row["avg_ret_1m"] or 0.0), 2),
            "avg_ret_3m": round(float(row["avg_ret_3m"] or 0.0), 2),
            "avg_dd": round(float(row["avg_dd"] or -15.0), 2),
        }
    return stats


def _score_to_action(signal_type, score):
    """Map signal type and confidence score (0-100) to BUY / HOLD / REDUCE / SELL."""
    st_lower = str(signal_type).lower()
    if "death" in st_lower or "sell" in st_lower:
        return "SELL"
    if score >= 65:
        return "BUY"
    if score >= 45:
        return "HOLD"
    return "REDUCE"


def generate_recommendations(db_path, lookback_days=45, table_name="SIGNAL_RECOMMENDATIONS"):
    """
    Build statistical stock recommendations from recent signals + historical SIGNAL_RETURNS.
    Saves results to SQLite table SIGNAL_RECOMMENDATIONS.
    """
    conn = sqlite3.connect(db_path)
    try:
        hist_stats = compute_historical_signal_stats(conn)

        # Latest stock prices & company names
        prices_df = pd.read_sql_query(
            "SELECT UPPER(SYMBOL) AS Symbol, Close AS Current_Price, DATE(Date) AS Price_Date FROM STOCK_PRICES",
            conn,
        )
        details_df = pd.read_sql_query(
            """
            SELECT UPPER(SYMBOL) AS Symbol, COMPANY_NAME AS Company_Name, EXCHANGE AS Exchange
            FROM STOCK_DETAILS
            WHERE EXCHANGE != 'BSE'
              AND UPDATE_DATE = (SELECT MAX(UPDATE_DATE) FROM STOCK_DETAILS)
            """,
            conn,
        )

        # Recent Accumulation signals
        has_stage = _has_column(conn, "SIGNAL_ACCUMULATION_STEADY", "Signal_Stage")
        acc_df = pd.read_sql_query(
            f"""
            SELECT UPPER(Symbol) AS Symbol,
                   DATE(Date) AS Signal_Date,
                   {"COALESCE(Signal_Stage, 'Accumulation')" if has_stage else "'Accumulation'"} AS Signal_Type,
                   Close AS Signal_Price,
                   RSI,
                   AD_Slope,
                   Avg_Volume_Spike
                   {", Accum_Score" if _has_column(conn, "SIGNAL_ACCUMULATION_STEADY", "Accum_Score") else ""}
            FROM SIGNAL_ACCUMULATION_STEADY
            WHERE DATE(Date) >= DATE('now', '-{int(lookback_days)} days')
               OR DATE(Date) >= (SELECT DATE(MAX(Date), '-{int(lookback_days)} days') FROM SIGNAL_ACCUMULATION_STEADY)
            """,
            conn,
        )

        # Recent EMA Cross signals
        ema_df = pd.read_sql_query(
            f"""
            SELECT UPPER(Symbol) AS Symbol,
                   DATE(Date_2) AS Signal_Date,
                   signal_2 AS Signal_Type,
                   Price_2 AS Signal_Price,
                   Vol2,
                   Mom2,
                   upFrom52wlow
            FROM SIGNAL_EMA_CROSS
            WHERE Date_2 IS NOT NULL
              AND (DATE(Date_2) >= DATE('now', '-{int(lookback_days)} days')
                   OR DATE(Date_2) >= (SELECT DATE(MAX(Date_2), '-{int(lookback_days)} days') FROM SIGNAL_EMA_CROSS WHERE Date_2 IS NOT NULL))
            """,
            conn,
        )

        frames = []
        if not acc_df.empty:
            frames.append(acc_df)
        if not ema_df.empty:
            frames.append(ema_df)

        if not frames:
            rec_df = pd.DataFrame(columns=[
                "Symbol", "Company_Name", "Signal_Type", "Signal_Date", "Signal_Price",
                "Current_Price", "Return_Since_Signal_Pct", "Confidence_Score", "Action",
                "Hist_Win_Rate_1M_Pct", "Hist_Avg_1M_Pct", "Hist_Avg_DD_Pct", "Rationale", "Updated_At"
            ])
            rec_df.to_sql(table_name, conn, if_exists="replace", index=False)
            return rec_df

        all_sig = pd.concat(frames, ignore_index=True)
        all_sig["Signal_Date_dt"] = pd.to_datetime(all_sig["Signal_Date"], errors="coerce")
        all_sig = all_sig.dropna(subset=["Symbol", "Signal_Date_dt"]).sort_values("Signal_Date_dt", ascending=False)

        # Keep latest signal per (Symbol, Signal_Type)
        all_sig = all_sig.drop_duplicates(subset=["Symbol", "Signal_Type"], keep="first")

        # Merge prices & company names
        all_sig = all_sig.merge(prices_df, on="Symbol", how="left")
        all_sig = all_sig.merge(details_df.drop_duplicates(subset=["Symbol"]), on="Symbol", how="left")

        max_dt = all_sig["Signal_Date_dt"].max()
        rows = []
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for _, r in all_sig.iterrows():
            st = str(r["Signal_Type"])
            default_hist = {"win_rate_1m": 50.0, "avg_ret_1m": 0.0, "avg_dd": -15.0, "total_signals": 0}
            h = hist_stats.get(st, hist_stats.get("Accumulation", default_hist) if "Accumulation" in st else default_hist)

            # 1. Historical edge (0-40 pts)
            hist_pts = np.clip((h["win_rate_1m"] - 30.0) / 40.0 * 40.0, 5.0, 40.0)

            # 2. Signal quality (0-40 pts)
            if "Accumulation" in st:
                if "Accum_Score" in r and pd.notna(r["Accum_Score"]):
                    qual_pts = np.clip(float(r["Accum_Score"]) * 0.4, 0.0, 40.0)
                else:
                    rsi = float(r["RSI"]) if pd.notna(r.get("RSI")) else 60.0
                    rsi_pts = np.clip((1.0 - abs(rsi - 60.0) / 20.0) * 20.0, 0.0, 20.0)
                    qual_pts = 15.0 + rsi_pts
            else:
                vol2 = float(r["Vol2"]) if pd.notna(r.get("Vol2")) else 1.5
                qual_pts = np.clip((vol2 - 1.0) / 2.5 * 40.0, 10.0, 40.0)

            # 3. Freshness (0-20 pts)
            age_days = max(0, (max_dt - r["Signal_Date_dt"]).days)
            fresh_pts = np.clip((1.0 - age_days / max(lookback_days, 1)) * 20.0, 0.0, 20.0)

            sig_p = pd.to_numeric(r.get("Signal_Price"), errors="coerce")
            cur_p = pd.to_numeric(r.get("Current_Price"), errors="coerce")
            ret_pct = round(((cur_p / sig_p) - 1.0) * 100.0, 2) if pd.notna(sig_p) and pd.notna(cur_p) and sig_p > 0 else np.nan

            # 4. Extension penalty: avoid recommending chasing stocks that already rallied hard
            ext_penalty = 0.0
            ext_note = ""
            if pd.notna(ret_pct) and "death" not in st.lower() and "sell" not in st.lower():
                if ret_pct > 50.0:
                    ext_penalty = 40.0
                    ext_note = f", +{ret_pct}% since signal (extended)"
                elif ret_pct > 30.0:
                    ext_penalty = 20.0 + (ret_pct - 30.0) / 20.0 * 15.0
                    ext_note = f", +{ret_pct}% since signal (extended)"
                elif ret_pct > 15.0:
                    ext_penalty = (ret_pct - 15.0) / 15.0 * 15.0
                    ext_note = f", +{ret_pct}% since signal"

            score = round(float(np.clip(hist_pts + qual_pts + fresh_pts - ext_penalty, 0.0, 100.0)), 1)
            action = _score_to_action(st, score)

            rationale = f"{st} ({h['win_rate_1m']}% hist 1M win rate, {age_days}d ago{ext_note})"
            rows.append({
                "Symbol": r["Symbol"],
                "Company_Name": r.get("Company_Name") or r["Symbol"],
                "Signal_Type": st,
                "Signal_Date": r["Signal_Date"],
                "Signal_Price": round(float(sig_p), 2) if pd.notna(sig_p) else None,
                "Current_Price": round(float(cur_p), 2) if pd.notna(cur_p) else None,
                "Return_Since_Signal_Pct": ret_pct if pd.notna(ret_pct) else None,
                "Confidence_Score": score,
                "Action": action,
                "Hist_Win_Rate_1M_Pct": h["win_rate_1m"],
                "Hist_Avg_1M_Pct": h["avg_ret_1m"],
                "Hist_Avg_DD_Pct": h["avg_dd"],
                "Rationale": rationale,
                "Updated_At": now_str,
            })

        rec_df = pd.DataFrame(rows).sort_values(["Confidence_Score", "Signal_Date"], ascending=[False, False]).reset_index(drop=True)
        rec_df.to_sql(table_name, conn, if_exists="replace", index=False)
        return rec_df
    finally:
        conn.close()


def _has_column(conn, table_name, col_name):
    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()]
    return col_name in cols
