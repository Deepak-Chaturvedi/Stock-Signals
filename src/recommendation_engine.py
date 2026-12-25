# src/recommendation_engine.py
"""
Self-Learning Multi-Horizon Stock Recommendation Engine (v1.4)
==============================================================
- Trains per-horizon (1M / 3M / 6M) L2-regularized logistic regression models
  with exponential time-decay weighting (half-life = 180 days) on 2022+
  matured SIGNAL_RETURNS outcomes.
- Strictly leak-free: blacklists post-signal overwritten columns (upFrom52wlow,
  currentPrice) and computes symbol track records only from strictly matured
  prior signals (prev_date + horizon_days <= current_date).
- Uses 2-Stage Profit-Lock + Trailing Stop exit rules (cut losers, let winners run)
  net of 0.40% NSE delivery transaction costs.
- Covers up to the past 12 months (lookback_days=365) with live price-tracked
  Trade_Status and dynamic Action updates.
"""

import datetime
import io
import sqlite3
import urllib.request
import numpy as np
import pandas as pd
from scipy.optimize import minimize

COST_PCT = 0.40
HALF_LIFE_DAYS = 180.0
BULLISH_TYPES = {"Golden cross", "Accumulation", "Early Accumulation", "Steady Accumulation"}

HORIZON_CONFIG = {
    "1M": {
        "col": "ret_1m",
        "days": 30,
        "fresh_window": 25,
        "sl_pct": 7.0,
        "sl_min": 6.0,
        "sl_max": 8.5,
        "t1_pct": 12.0,
        "t1_min": 10.0,
        "t1_max": 15.0,
        "trail_pct": 6.0,
        "use_sym_hist": True,
    },
    "3M": {
        "col": "ret_3m",
        "days": 90,
        "fresh_window": 45,
        "sl_pct": 11.0,
        "sl_min": 9.0,
        "sl_max": 12.0,
        "t1_pct": 20.0,
        "t1_min": 18.0,
        "t1_max": 25.0,
        "trail_pct": 10.0,
        "use_sym_hist": True,
    },
    "6M": {
        "col": "ret_6m",
        "days": 180,
        "fresh_window": 60,
        "sl_pct": 12.0,
        "sl_min": 10.0,
        "sl_max": 14.0,
        "t1_pct": 35.0,
        "t1_min": 25.0,
        "t1_max": 45.0,
        "trail_pct": 15.0,
        "use_sym_hist": True,
    },
}

ALL_SUMMARY_HORIZONS = [
    ("1M", "ret_1m", 7.0),
    ("3M", "ret_3m", 11.0),
    ("6M", "ret_6m", 15.0),
    ("1Y", "ret_1y", 20.0),
]

FEATURE_COLS = [
    "is_golden_cross",
    "is_accumulation",
    "signal_rank_inv",
    "breadth_wr_1m",
    "is_cluster_30d",
    "has_confluence_14d",
    "is_early_to_steady_30d",
    "is_early_golden_30d",
    "is_golden_repeat_30d",
    "is_over_cluster_60d",
    "prior_sym_edge",
    "vol2_z",
    "mom2_z",
    "rsi_opt",
    "ad_slope_z",
    "avg_vol_spike_z",
    # v1.4.1 Big-Winner Structural Archetype + Delivery Proxies
    "stage2_trend",
    "pct_from_52wh_z",
    "vcr_tight",
    "prior_12m_z",
    "ad_ok",
    "cmf60_z",
    "ud50_z",
    "eff20_z",
    "rsi21_cool",
]


def _has_column(conn, table_name, col_name):
    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()]
    return col_name in cols


def _compute_sl_pnl(df, h_col, sl_pct):
    """Simulate SL-only trailing strategy (cut losers at -sl_pct, let winners run), net of COST_PCT."""
    ret = pd.to_numeric(df[h_col], errors="coerce")
    dd_col = f"{h_col}_dd"
    if dd_col in df.columns:
        dd = pd.to_numeric(df[dd_col], errors="coerce")
        raw_pnl = np.where(dd.notna() & (dd <= -sl_pct), -sl_pct, ret)
    else:
        raw_pnl = ret
    return raw_pnl - COST_PCT


def compute_historical_signal_stats(conn):
    """
    Compute empirical 2022+ performance statistics from SIGNAL_RETURNS
    grouped by Signal_Type across all horizons, strictly excluding NULLs.
    Applies Empirical Bayes shrinkage (k=20) for Early/Steady Accumulation
    toward parent Accumulation when matured sample size n < 20.
    """
    try:
        sr = pd.read_sql_query(
            "SELECT * FROM SIGNAL_RETURNS WHERE Signal_date >= '2022-01-01' AND Signal_Type IS NOT NULL",
            conn,
        )
    except Exception:
        return {}

    if sr.empty:
        return {}

    raw_stats = {}
    for st, g in sr.groupby("Signal_Type"):
        st = str(st).strip()
        h_stats = {}
        for h_name, h_col, default_sl in ALL_SUMMARY_HORIZONS:
            if h_col not in g.columns:
                continue
            sub = g.dropna(subset=[h_col]).copy()
            n = len(sub)
            if n == 0:
                h_stats[h_name] = {"n": 0}
                continue

            rets = pd.to_numeric(sub[h_col], errors="coerce").dropna()
            pnls = pd.Series(_compute_sl_pnl(sub, h_col, default_sl)).dropna()
            wins = pnls[pnls > 0]
            losses = pnls[pnls <= 0]
            pf = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and losses.sum() != 0 else (2.0 if len(wins) > 0 else 0.0)

            max_col = f"{h_col}_max"
            dd_col = f"{h_col}_dd"
            ttp_col = f"{h_col}_time_to_peak"

            med_max = float(pd.to_numeric(sub[max_col], errors="coerce").median()) if max_col in sub.columns else 0.0
            winners = sub[pd.to_numeric(sub[h_col], errors="coerce") > 0]
            win_med_max = float(pd.to_numeric(winners[max_col], errors="coerce").median()) if (len(winners) and max_col in sub.columns) else med_max
            win_p25_dd = float(pd.to_numeric(winners[dd_col], errors="coerce").quantile(0.25)) if (len(winners) and dd_col in sub.columns) else -default_sl
            med_ttp = float(pd.to_numeric(winners[ttp_col], errors="coerce").median()) if (len(winners) and ttp_col in sub.columns) else 0.0

            h_stats[h_name] = {
                "n": int(n),
                "win_rate": round(float((rets > 0).mean() * 100.0), 1),
                "avg_ret": round(float(rets.mean()), 2),
                "median_ret": round(float(rets.median()), 2),
                "med_max_gain": round(0.0 if np.isnan(med_max) else med_max, 2),
                "win_med_max_gain": round(0.0 if np.isnan(win_med_max) else win_med_max, 2),
                "win_p25_dd": round(-default_sl if np.isnan(win_p25_dd) else win_p25_dd, 2),
                "med_ttp": round(0.0 if np.isnan(med_ttp) else med_ttp, 1),
                "net_exp": round(float(pnls.mean()), 2) if len(pnls) else 0.0,
                "profit_factor": round(min(pf, 9.99), 2),
            }

        dd_full = pd.to_numeric(g["ret_sinceSignal_dd"], errors="coerce").dropna() if "ret_sinceSignal_dd" in g.columns else pd.Series(dtype=float)
        h1m = h_stats.get("1M", {})
        h3m = h_stats.get("3M", {})
        raw_stats[st] = {
            "total_signals": int(len(g)),
            "win_rate_1m": h1m.get("win_rate", 40.0) if h1m.get("n", 0) > 0 else 40.0,
            "win_rate_3m": h3m.get("win_rate", 43.0) if h3m.get("n", 0) > 0 else 43.0,
            "avg_ret_1m": h1m.get("avg_ret", 0.0) if h1m.get("n", 0) > 0 else 0.0,
            "avg_ret_3m": h3m.get("avg_ret", 0.0) if h3m.get("n", 0) > 0 else 0.0,
            "avg_dd": round(float(dd_full.mean()), 2) if len(dd_full) else -15.0,
            "horizons": h_stats,
        }

    # Empirical Bayes shrinkage (k=20) for Early/Steady Accumulation toward parent Accumulation
    parent_acc = raw_stats.get("Accumulation")
    if parent_acc:
        k = 20.0
        for child in ["Early Accumulation", "Steady Accumulation"]:
            if child not in raw_stats:
                raw_stats[child] = {
                    "total_signals": 0,
                    "win_rate_1m": parent_acc["win_rate_1m"],
                    "win_rate_3m": parent_acc["win_rate_3m"],
                    "avg_ret_1m": parent_acc["avg_ret_1m"],
                    "avg_ret_3m": parent_acc["avg_ret_3m"],
                    "avg_dd": parent_acc["avg_dd"],
                    "horizons": {h: dict(v) for h, v in parent_acc["horizons"].items()},
                }
            else:
                cs = raw_stats[child]
                for h_name in [h[0] for h in ALL_SUMMARY_HORIZONS]:
                    ch = cs["horizons"].get(h_name, {"n": 0})
                    ph = parent_acc["horizons"].get(h_name, {"n": 0})
                    n_c = ch.get("n", 0)
                    if n_c < k and ph.get("n", 0) > 0:
                        if n_c == 0:
                            cs["horizons"][h_name] = dict(ph, n=0)
                        else:
                            w = n_c / (n_c + k)
                            blended = {"n": n_c}
                            for key in ["win_rate", "avg_ret", "median_ret", "med_max_gain", "win_med_max_gain", "win_p25_dd", "med_ttp", "net_exp", "profit_factor"]:
                                blended[key] = round(w * ch.get(key, 0.0) + (1.0 - w) * ph.get(key, 0.0), 2)
                            cs["horizons"][h_name] = blended
                cs["win_rate_1m"] = cs["horizons"].get("1M", {}).get("win_rate", parent_acc["win_rate_1m"])
                cs["win_rate_3m"] = cs["horizons"].get("3M", {}).get("win_rate", parent_acc["win_rate_3m"])
                cs["avg_ret_1m"] = cs["horizons"].get("1M", {}).get("avg_ret", parent_acc["avg_ret_1m"])
                cs["avg_ret_3m"] = cs["horizons"].get("3M", {}).get("avg_ret", parent_acc["avg_ret_3m"])

    return raw_stats


def build_performance_summary_df(hist_stats):
    """Build SIGNAL_PERFORMANCE_SUMMARY DataFrame from computed historical stats."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for st, st_data in sorted(hist_stats.items()):
        horizons = st_data.get("horizons", {})
        for h_name, _, _ in ALL_SUMMARY_HORIZONS:
            h = horizons.get(h_name, {})
            if h.get("n", 0) == 0:
                continue
            rows.append({
                "Signal_Type": st,
                "Horizon": h_name,
                "Matured_Signals": h["n"],
                "Win_Rate_Pct": h["win_rate"],
                "Avg_Return_Pct": h["avg_ret"],
                "Median_Return_Pct": h["median_ret"],
                "Med_Max_Gain_Pct": h["med_max_gain"],
                "Win_P25_DD_Pct": h["win_p25_dd"],
                "Med_Days_To_Peak": h["med_ttp"],
                "Net_Expectancy_Pct": h["net_exp"],
                "Profit_Factor": h["profit_factor"],
                "Updated_At": now_str,
            })
    return pd.DataFrame(rows)


def compute_signal_breadth_regime(sr_df, as_of_date):
    """
    Zero-lookahead signal breadth regime from matured bullish signals whose
    Signal_date is in [as_of_date - 75d, as_of_date - 31d].
    """
    if sr_df is None or sr_df.empty:
        return "NEUTRAL", 40.0

    as_of = pd.to_datetime(as_of_date)
    lo = as_of - pd.Timedelta(days=75)
    hi = as_of - pd.Timedelta(days=31)

    sig_dt = pd.to_datetime(sr_df["Signal_date"], errors="coerce")
    mask = (
        sr_df["Signal_Type"].isin(BULLISH_TYPES)
        & (sig_dt >= lo)
        & (sig_dt <= hi)
        & sr_df["ret_1m"].notna()
    )
    sub = sr_df.loc[mask, "ret_1m"]
    if len(sub) < 15:
        return "NEUTRAL", 40.0

    wr = round(float((pd.to_numeric(sub, errors="coerce") > 0).mean() * 100.0), 1)
    if wr >= 45.0:
        return "HOT", wr
    if wr >= 35.0:
        return "NEUTRAL", wr
    return "COLD", wr


def _build_symbol_history_lookup(sr_df):
    """
    Pre-index bullish signals per symbol sorted by Signal_date for fast
    zero-leakage matured prior history lookups.
    """
    if sr_df is None or sr_df.empty:
        return {}

    bull = sr_df[sr_df["Signal_Type"].isin(BULLISH_TYPES)].copy()
    bull["Symbol"] = bull["Symbol"].astype(str).str.upper().str.strip()
    bull["Signal_date_dt"] = pd.to_datetime(bull["Signal_date"], errors="coerce")
    bull = bull.dropna(subset=["Symbol", "Signal_date_dt"]).sort_values("Signal_date_dt")

    lookup = {}
    def _col_arr(g_df, col_name):
        return pd.to_numeric(g_df[col_name], errors="coerce").values if col_name in g_df.columns else np.full(len(g_df), np.nan)

    for sym, g in bull.groupby("Symbol"):
        lookup[sym] = {
            "dates": g["Signal_date_dt"].values,
            "types": g["Signal_Type"].values,
            "ret_1m": _col_arr(g, "ret_1m"),
            "ret_3m": _col_arr(g, "ret_3m"),
            "ret_6m": _col_arr(g, "ret_6m"),
            "ret_1m_max": _col_arr(g, "ret_1m_max"),
            "ret_3m_max": _col_arr(g, "ret_3m_max"),
            "ret_6m_max": _col_arr(g, "ret_6m_max"),
            "ret_1m_dd": _col_arr(g, "ret_1m_dd"),
            "ret_3m_dd": _col_arr(g, "ret_3m_dd"),
            "ret_6m_dd": _col_arr(g, "ret_6m_dd"),
        }
    return lookup


def get_symbol_matured_history(lookup, symbol, signal_date, signal_type, horizon_days):
    """
    Return strictly matured prior signal stats for (symbol, signal_date).
    Only includes prior signals where prev_date + horizon_days <= signal_date.
    """
    default_out = {
        "prior_n": 0, "prior_avg_ret": 0.0, "prior_wr": np.nan,
        "prior_med_dd": np.nan, "prior_med_max": np.nan,
        "is_cluster_30d": 0, "has_confluence_14d": 0,
        "is_early_to_steady_30d": 0, "is_early_golden_30d": 0,
        "is_golden_repeat_30d": 0, "is_over_cluster_60d": 0,
    }
    entry = lookup.get(str(symbol).upper().strip())
    if not entry:
        return default_out

    cur_dt = np.datetime64(pd.to_datetime(signal_date))
    dates = entry["dates"]
    types = entry["types"]
    cur_st = str(signal_type).strip()

    # Prior signals strictly before cur_dt
    prior_mask = dates < cur_dt
    prior30_mask = prior_mask & (dates >= cur_dt - np.timedelta64(30, "D"))
    prior60_mask = prior_mask & (dates >= cur_dt - np.timedelta64(60, "D"))
    is_cluster_30d = int(np.any(prior30_mask))
    prior30_types = set(str(t).strip() for t in types[prior30_mask])

    is_early_to_steady_30d = int(cur_st == "Steady Accumulation" and "Early Accumulation" in prior30_types)
    is_early_golden_30d = int(
        (cur_st == "Golden cross" and "Early Accumulation" in prior30_types)
        or (cur_st == "Early Accumulation" and "Golden cross" in prior30_types)
    )
    is_golden_repeat_30d = int(cur_st == "Golden cross" and "Golden cross" in prior30_types)
    is_over_cluster_60d = int(np.sum(prior60_mask) >= 3)

    # Confluence: both Golden cross and Accumulation within +/-14d (not in future beyond cur_dt)
    win14_mask = (dates >= cur_dt - np.timedelta64(14, "D")) & (dates <= cur_dt)
    recent_types = set(types[win14_mask])
    is_cur_ema = "Golden cross" in cur_st
    has_other = any("Accumulation" in t for t in recent_types) if is_cur_ema else ("Golden cross" in recent_types)
    has_confluence_14d = int(has_other)

    col_key = "ret_6m" if horizon_days >= 150 else ("ret_3m" if horizon_days >= 60 else "ret_1m")
    rets = entry[col_key]
    cutoff = cur_dt - np.timedelta64(horizon_days, "D")
    matured_mask = (dates <= cutoff) & (~np.isnan(rets))

    if not np.any(matured_mask):
        return {
            **default_out,
            "is_cluster_30d": is_cluster_30d,
            "has_confluence_14d": has_confluence_14d,
            "is_early_to_steady_30d": is_early_to_steady_30d,
            "is_early_golden_30d": is_early_golden_30d,
            "is_golden_repeat_30d": is_golden_repeat_30d,
            "is_over_cluster_60d": is_over_cluster_60d,
        }

    m_rets = rets[matured_mask]
    m_dds = entry[f"{col_key}_dd"][matured_mask]
    m_maxs = entry[f"{col_key}_max"][matured_mask]
    m_dds = m_dds[~np.isnan(m_dds)]
    m_maxs = m_maxs[~np.isnan(m_maxs)]

    return {
        "prior_n": int(len(m_rets)),
        "prior_avg_ret": float(np.mean(m_rets)),
        "prior_wr": float(np.mean(m_rets > 0) * 100.0),
        "prior_med_dd": float(np.median(m_dds)) if len(m_dds) else np.nan,
        "prior_med_max": float(np.median(m_maxs)) if len(m_maxs) else np.nan,
        "is_cluster_30d": is_cluster_30d,
        "has_confluence_14d": has_confluence_14d,
        "is_early_to_steady_30d": is_early_to_steady_30d,
        "is_early_golden_30d": is_early_golden_30d,
        "is_golden_repeat_30d": is_golden_repeat_30d,
        "is_over_cluster_60d": is_over_cluster_60d,
    }


def _load_leak_free_signal_features(conn):
    """
    Load strictly signal-time technical features joined on (Symbol, Signal_date).
    Explicitly EXCLUDES upFrom52wlow and currentPrice (overwritten post-signal).
    """
    acc_has_score = _has_column(conn, "SIGNAL_ACCUMULATION_STEADY", "Accum_Score")
    acc_q = f"""
        SELECT UPPER(Symbol) AS Symbol,
               DATE(Date) AS Signal_date,
               RSI,
               AD_Slope,
               Avg_Volume_Spike
               {", Accum_Score" if acc_has_score else ""}
        FROM SIGNAL_ACCUMULATION_STEADY
        WHERE DATE(Date) >= '2022-01-01'
    """
    ema_q = """
        SELECT UPPER(Symbol) AS Symbol,
               DATE(Date_2) AS Signal_date,
               Vol2,
               Mom2
        FROM SIGNAL_EMA_CROSS
        WHERE Date_2 IS NOT NULL AND DATE(Date_2) >= '2022-01-01'
    """
    try:
        acc_f = pd.read_sql_query(acc_q, conn).drop_duplicates(subset=["Symbol", "Signal_date"])
    except Exception:
        acc_f = pd.DataFrame(columns=["Symbol", "Signal_date"])
    try:
        ema_f = pd.read_sql_query(ema_q, conn).drop_duplicates(subset=["Symbol", "Signal_date"])
    except Exception:
        ema_f = pd.DataFrame(columns=["Symbol", "Signal_date"])

    return acc_f, ema_f


def _extract_feature_matrix(df, sym_lookup, breadth_series, horizon_key):
    """Build strictly leak-free standardized feature matrix for a horizon."""
    cfg = HORIZON_CONFIG[horizon_key]
    h_days = cfg["days"]
    use_sym_hist = cfg["use_sym_hist"]

    rows = []
    for idx, r in df.iterrows():
        st = str(r.get("Signal_Type", ""))
        sym = str(r.get("Symbol", "")).upper().strip()
        sdt = r.get("Signal_date_dt")

        hist = get_symbol_matured_history(sym_lookup, sym, sdt, st, h_days)
        prior_edge = 0.0
        if use_sym_hist and hist["prior_n"] > 0:
            # Very low capped weight for same-stock history (shrinkage k=5)
            prior_edge = float(np.clip((hist["prior_n"] / (hist["prior_n"] + 5.0)) * hist["prior_avg_ret"], -4.0, 4.0) * 0.25)

        rank = pd.to_numeric(r.get("Signal_Rank"), errors="coerce")
        rank_inv = 1.0 / (1.0 + max(1.0, float(rank))) if pd.notna(rank) else 0.1

        vol2 = pd.to_numeric(r.get("Vol2"), errors="coerce")
        mom2 = pd.to_numeric(r.get("Mom2"), errors="coerce")
        rsi = pd.to_numeric(r.get("RSI"), errors="coerce")
        ad_slope = pd.to_numeric(r.get("AD_Slope"), errors="coerce")
        avg_spike = pd.to_numeric(r.get("Avg_Volume_Spike"), errors="coerce")

        s2_v = pd.to_numeric(r.get("Stage2_Trend"), errors="coerce")
        wh_v = pd.to_numeric(r.get("Pct_From_52WH"), errors="coerce")
        vcr_v = pd.to_numeric(r.get("VCR_10_50"), errors="coerce")
        p12_v = pd.to_numeric(r.get("Prior_12M_Ret"), errors="coerce")
        ad_ok_v = pd.to_numeric(r.get("AD_OK"), errors="coerce")
        cmf60_v = pd.to_numeric(r.get("CMF_60"), errors="coerce")
        ud50_v = pd.to_numeric(r.get("UD_Vol_50"), errors="coerce")
        eff20_v = pd.to_numeric(r.get("Eff_20"), errors="coerce")
        rsi21_c_v = pd.to_numeric(r.get("RSI21_Cool"), errors="coerce")

        rows.append({
            "is_golden_cross": 1.0 if "Golden cross" in st else 0.0,
            "is_accumulation": 1.0 if "Accumulation" in st else 0.0,
            "signal_rank_inv": rank_inv,
            "breadth_wr_1m": float(breadth_series.loc[idx]) if idx in breadth_series.index else 40.0,
            "is_cluster_30d": float(hist["is_cluster_30d"]),
            "has_confluence_14d": float(hist["has_confluence_14d"]),
            "is_early_to_steady_30d": float(hist["is_early_to_steady_30d"]),
            "is_early_golden_30d": float(hist["is_early_golden_30d"]),
            "is_golden_repeat_30d": float(hist["is_golden_repeat_30d"]),
            "is_over_cluster_60d": float(hist["is_over_cluster_60d"]),
            "prior_sym_edge": float(prior_edge),
            "vol2_z": float(np.clip((vol2 - 1.8) / 1.5, -2.0, 3.0)) if pd.notna(vol2) else 0.0,
            "mom2_z": float(np.clip(mom2 / 25.0, -2.0, 3.0)) if pd.notna(mom2) else 0.0,
            "rsi_opt": float(np.clip(1.0 - abs(rsi - 60.0) / 20.0, 0.0, 1.0)) if pd.notna(rsi) else 0.5,
            "ad_slope_z": float(np.clip(ad_slope / 0.15, -2.0, 3.0)) if pd.notna(ad_slope) else 0.0,
            "avg_vol_spike_z": float(np.clip((avg_spike - 1.2) / 1.0, -2.0, 2.0)) if pd.notna(avg_spike) else 0.0,
            "stage2_trend": float(s2_v) if pd.notna(s2_v) else 0.5,
            "pct_from_52wh_z": float(np.clip((wh_v + 15.0) / 15.0, -2.5, 1.5)) if pd.notna(wh_v) else 0.0,
            "vcr_tight": float(np.clip((1.0 - vcr_v) / 0.35, -1.5, 1.5)) if pd.notna(vcr_v) else 0.0,
            "prior_12m_z": float(np.clip((p12_v - 20.0) / 40.0, -2.0, 2.5)) if pd.notna(p12_v) else 0.0,
            "ad_ok": float(ad_ok_v) if pd.notna(ad_ok_v) else 0.5,
            "cmf60_z": float(np.clip(cmf60_v / 0.15, -2.0, 2.0)) if pd.notna(cmf60_v) else 0.0,
            "ud50_z": float(np.clip((ud50_v - 1.1) / 0.5, -2.0, 2.5)) if pd.notna(ud50_v) else 0.0,
            "eff20_z": float(np.clip((eff20_v - 0.30) / 0.20, -1.5, 2.0)) if pd.notna(eff20_v) else 0.0,
            "rsi21_cool": float(rsi21_c_v) if pd.notna(rsi21_c_v) else 0.5,
        })

    return pd.DataFrame(rows, index=df.index)[FEATURE_COLS]


def _sigmoid(z):
    z = np.clip(z, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic_model(X_df, y, sample_weights, l2_reg=2.0):
    """Fit L2-regularized logistic regression via scipy.optimize.minimize."""
    X = X_df.values.astype(float)
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds[stds < 1e-6] = 1.0
    Xn = np.clip((X - means) / stds, -3.5, 3.5)

    n_samples, n_feat = Xn.shape
    w0 = np.zeros(n_feat + 1, dtype=float)
    sw = sample_weights / (sample_weights.mean() + 1e-9)

    def loss_and_grad(params):
        w = params[:-1]
        b = params[-1]
        logits = Xn @ w + b
        p = _sigmoid(logits)
        eps = 1e-9
        bce = -np.mean(sw * (y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)))
        reg = 0.5 * (l2_reg / max(n_samples, 1)) * np.sum(w ** 2)
        diff = sw * (p - y) / n_samples
        grad_w = Xn.T @ diff + (l2_reg / max(n_samples, 1)) * w
        grad_b = np.sum(diff)
        return bce + reg, np.append(grad_w, grad_b)

    res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 300})
    return {
        "weights": res.x[:-1],
        "bias": float(res.x[-1]),
        "means": means,
        "stds": stds,
        "converged": bool(res.success),
    }


def predict_proba_model(model, X_df):
    """Predict win probabilities using fitted logistic model."""
    if model is None:
        return np.full(len(X_df), 0.38)
    X = X_df.values.astype(float)
    Xn = np.clip((X - model["means"]) / model["stds"], -3.5, 3.5)
    return _sigmoid(Xn @ model["weights"] + model["bias"])


def _compute_breadth_series_for_df(sr_df):
    """Compute zero-lookahead rolling 1M breadth win rate for every date in sr_df."""
    bull = sr_df[sr_df["Signal_Type"].isin(BULLISH_TYPES) & sr_df["ret_1m"].notna()].copy()
    if bull.empty:
        return pd.Series(40.0, index=sr_df.index)

    b_dates = bull["Signal_date_dt"].values
    b_win = (pd.to_numeric(bull["ret_1m"], errors="coerce") > 0).values

    unique_dates = sr_df["Signal_date_dt"].dropna().unique()
    date_map = {}
    for d in unique_dates:
        d64 = np.datetime64(d)
        lo = d64 - np.timedelta64(75, "D")
        hi = d64 - np.timedelta64(31, "D")
        m = (b_dates >= lo) & (b_dates <= hi)
        date_map[d] = float(np.mean(b_win[m]) * 100.0) if np.sum(m) >= 15 else 40.0

    return sr_df["Signal_date_dt"].map(date_map).fillna(40.0)


def _train_and_audit_horizons(sr_df, acc_f, ema_f, sym_lookup):
    """
    Train per-horizon self-learning models on matured 2022+ bullish signals
    and run out-of-sample walk-forward validation (60% train / 40% test).
    Auto-calibrates the STRONG BUY threshold per horizon from OOS Profit Factor.
    """
    models = {}
    audit_rows = []
    calibrated_thresholds = {k: 80.0 for k in HORIZON_CONFIG}
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if sr_df.empty:
        return models, pd.DataFrame(), calibrated_thresholds

    bull = sr_df[sr_df["Signal_Type"].isin(BULLISH_TYPES)].copy()
    bull["Symbol"] = bull["Symbol"].astype(str).str.upper().str.strip()
    bull["Signal_date_str"] = bull["Signal_date_dt"].dt.strftime("%Y-%m-%d")

    if not acc_f.empty:
        bull = bull.merge(acc_f, left_on=["Symbol", "Signal_date_str"], right_on=["Symbol", "Signal_date"], how="left", suffixes=("", "_acc"))
    if not ema_f.empty:
        bull = bull.merge(ema_f, left_on=["Symbol", "Signal_date_str"], right_on=["Symbol", "Signal_date"], how="left", suffixes=("", "_ema"))

    breadth_s = _compute_breadth_series_for_df(bull)
    max_dt = bull["Signal_date_dt"].max()

    for h_key, cfg in HORIZON_CONFIG.items():
        h_col = cfg["col"]
        sl_pct = cfg["sl_pct"]
        sub = bull.dropna(subset=[h_col]).sort_values("Signal_date_dt").copy()
        if len(sub) < 40:
            models[h_key] = None
            continue

        # Prefer true day-by-day simulated P&L (Trail10) for 1M/3M; SL-cut for 6M
        sim_col = "sim_trail10_ret" if h_key in ("1M", "3M") else None
        if sim_col and sim_col in sub.columns and sub[sim_col].notna().sum() >= 40:
            sim_vals = pd.to_numeric(sub[sim_col], errors="coerce")
            fallback_vals = pd.Series(_compute_sl_pnl(sub, h_col, sl_pct), index=sub.index)
            pnls = sim_vals.fillna(fallback_vals).values
        else:
            pnls = _compute_sl_pnl(sub, h_col, sl_pct)

        y = (pnls > 0).astype(float)
        avg_win = float(np.mean(pnls[pnls > 0])) if np.any(pnls > 0) else cfg["t1_pct"]
        avg_loss = float(abs(np.mean(pnls[pnls <= 0]))) if np.any(pnls <= 0) else sl_pct

        X_all = _extract_feature_matrix(sub, sym_lookup, breadth_s.loc[sub.index], h_key)
        age_days = np.maximum(0.0, (max_dt - sub["Signal_date_dt"]).dt.days.values.astype(float))
        weights = np.power(0.5, age_days / HALF_LIFE_DAYS)

        # 1. Walk-forward out-of-sample audit (chronological 60% train / 40% test)
        split_idx = int(len(sub) * 0.60)
        if split_idx >= 30 and (len(sub) - split_idx) >= 20:
            wf_model = fit_logistic_model(X_all.iloc[:split_idx], y[:split_idx], weights[:split_idx], l2_reg=3.0)
            test_probs = predict_proba_model(wf_model, X_all.iloc[split_idx:])
            test_pnls = pnls[split_idx:]
            test_exp = test_probs * avg_win - (1.0 - test_probs) * avg_loss
            # Smooth asymptotic score mapping matching production
            test_scores = np.clip(98.0 / (1.0 + np.exp(-(test_exp * 0.42))), 2.0, 98.0)

            # Auto-calibrate STRONG BUY threshold (lowest cutoff >= 75 with n >= 10 and PF >= 2.0)
            best_sb = 80.0
            for cand in [75.0, 78.0, 80.0, 82.0, 85.0]:
                cm = test_scores >= cand
                if np.sum(cm) >= 10:
                    cp = test_pnls[cm]
                    cw, cl = cp[cp > 0], cp[cp <= 0]
                    cpf = float(cw.sum() / abs(cl.sum())) if len(cl) > 0 and cl.sum() != 0 else 2.0
                    if cpf >= 2.0 and np.mean(cp) > 0:
                        best_sb = cand
                        break
            calibrated_thresholds[h_key] = best_sb

            for tier_label, lo_s, hi_s in [
                (f"STRONG BUY (>={int(best_sb)})", best_sb, 101.0),
                (f"BUY (65-{int(best_sb)-1})", 65.0, best_sb),
                ("HOLD/WATCH (45-64)", 45.0, 65.0),
                ("SELL / WEAK (<45)", 0.0, 45.0),
            ]:
                m = (test_scores >= lo_s) & (test_scores < hi_s)
                if np.sum(m) == 0:
                    continue
                t_p = test_pnls[m]
                w_p = t_p[t_p > 0]
                l_p = t_p[t_p <= 0]
                pf = float(w_p.sum() / abs(l_p.sum())) if len(l_p) > 0 and l_p.sum() != 0 else (2.0 if len(w_p) > 0 else 0.0)
                audit_rows.append({
                    "Horizon": h_key,
                    "Tier": tier_label,
                    "OOS_Signals": int(np.sum(m)),
                    "Win_Rate_Pct": round(float(np.mean(t_p > 0) * 100.0), 1),
                    "Net_Expectancy_Pct": round(float(np.mean(t_p)), 2),
                    "Profit_Factor": round(min(pf, 9.99), 2),
                    "Avg_Win_Pct": round(float(np.mean(w_p)), 2) if len(w_p) else 0.0,
                    "Avg_Loss_Pct": round(float(np.mean(l_p)), 2) if len(l_p) else 0.0,
                    "Updated_At": now_str,
                })

        # 2. Fit full production model on all matured signals
        prod_model = fit_logistic_model(X_all, y, weights, l2_reg=3.0)
        prod_model["avg_win"] = avg_win
        prod_model["avg_loss"] = avg_loss
        models[h_key] = prod_model

    return models, pd.DataFrame(audit_rows), calibrated_thresholds


def _calibrate_stock_levels(signal_price, h_key, hist_stats_st, sym_hist):
    """
    Compute stock-adjusted Stop-Loss %, Target 1 %, Trail Stop %, and price levels.
    Never uses a hard profit cap; Target 1 is the partial profit-book & breakeven trigger.
    """
    cfg = HORIZON_CONFIG[h_key]
    sl_pct = cfg["sl_pct"]
    t1_pct = cfg["t1_pct"]

    # Blend with signal-type empirical winner P25 drawdown & median max gain
    st_h = hist_stats_st.get("horizons", {}).get(h_key, {})
    if st_h.get("n", 0) >= 20:
        emp_sl = abs(float(st_h.get("win_p25_dd", -sl_pct)))
        sl_pct = 0.6 * sl_pct + 0.4 * emp_sl
        emp_t1 = float(st_h.get("win_med_max_gain", t1_pct))
        t1_pct = 0.6 * t1_pct + 0.4 * emp_t1

    # Adjust slightly with stock's own matured history if available
    if sym_hist["prior_n"] >= 2:
        if pd.notna(sym_hist["prior_med_dd"]):
            sl_pct = 0.75 * sl_pct + 0.25 * abs(float(sym_hist["prior_med_dd"]))
        if pd.notna(sym_hist["prior_med_max"]):
            t1_pct = 0.75 * t1_pct + 0.25 * float(sym_hist["prior_med_max"])

    sl_pct = round(float(np.clip(sl_pct, cfg["sl_min"], cfg["sl_max"])), 1)
    t1_pct = round(float(np.clip(t1_pct, cfg["t1_min"], cfg["t1_max"])), 1)
    trail_pct = cfg["trail_pct"]

    sl_price = round(signal_price * (1.0 - sl_pct / 100.0), 2)
    t1_price = round(signal_price * (1.0 + t1_pct / 100.0), 2)
    rr_ratio = round(t1_pct / sl_pct, 2) if sl_pct > 0 else 1.5

    return {
        "sl_pct": sl_pct,
        "t1_pct": t1_pct,
        "trail_pct": trail_pct,
        "sl_price": sl_price,
        "t1_price": t1_price,
        "rr_ratio": rr_ratio,
        "max_hold_days": cfg["days"],
    }


def _compute_freshness_adj(age_days, h_key):
    """Smooth multi-horizon freshness weighting (no hard 30d cutoff)."""
    is_6m = h_key == "6M"
    if age_days <= 15:
        return 6.0
    if age_days <= 30:
        return 2.0
    if age_days <= 60:
        return -1.5 if is_6m else -3.0
    if age_days <= 90:
        return -5.0 if is_6m else -8.0
    if age_days <= 180:
        return -11.0 if is_6m else -15.0
    return -18.0 if is_6m else -22.0


def evaluate_live_status_and_action(
    signal_type,
    score,
    exp_net_ret,
    signal_price,
    current_price,
    entry_zone_high,
    t1_price,
    sl_price,
    trail_pct,
    rr_ratio,
    days_since_signal,
    max_hold_days,
    post_max_price=None,
    strong_buy_thresh=80.0,
    is_stretched=False,
    entry_zone_low=None,
    live_broken_trend=False,
    pct_from_52wh=None,
    pct_above_ema20=None,
):
    """
    Determine live Trade_Status and dynamic Action by tracking Signal_Price,
    Current_Price, Target 1, Stop-Loss, Trailing Stop, Live Trend/Entry Gates,
    Overextension, and Max Hold Days.
    """
    st_lower = str(signal_type).lower()
    if "death" in st_lower or "sell" in st_lower:
        return "BEARISH SIGNAL", "SELL", "Exit / Skip"

    ret_pct = ((current_price / signal_price) - 1.0) * 100.0 if signal_price > 0 else 0.0
    peak_p = max(float(current_price), float(post_max_price)) if pd.notna(post_max_price) else float(current_price)

    if current_price <= sl_price:
        return "STOP HIT", "SELL", "Exit / Skip"

    if peak_p >= t1_price:
        if current_price <= peak_p * (1.0 - trail_pct / 100.0):
            return "TRAIL STOP HIT", "SELL", "Exit / Skip"
        if current_price >= t1_price:
            return "TARGET 1 HIT — TRAIL", "BOOK PROFIT", "Book 40% + Trail"
        return "BREAKEVEN TRAIL", "HOLD", "Trail Stop"

    if days_since_signal > max_hold_days:
        if ret_pct <= 2.0:
            return "TIME STOP", "SELL", "Exit / Skip"
        return "TRENDING — TRAIL", "HOLD", "Trail Stop"

    if live_broken_trend or (days_since_signal > 15 and ret_pct <= -6.0):
        return "BROKEN TREND", "SELL", "Exit / Skip"

    # Determine soft entry-condition flags (no hard HOLD veto; penalties applied to prob/score)
    is_weak_rs = pct_from_52wh is not None and pd.notna(pct_from_52wh) and float(pct_from_52wh) < -35.0
    is_below_entry = (
        (entry_zone_low is not None and pd.notna(entry_zone_low) and current_price < float(entry_zone_low))
        or (pct_above_ema20 is not None and pd.notna(pct_above_ema20) and float(pct_above_ema20) < -2.0)
    )
    is_extended = current_price > entry_zone_high

    # Live Risk:Reward from Current_Price (softened floor 1.0; penalty between 1.0 and 1.5)
    if current_price > sl_price and t1_price > current_price:
        live_rr = (t1_price - current_price) / (current_price - sl_price)
        eff_rr = min(float(rr_ratio), float(live_rr))
    else:
        eff_rr = float(rr_ratio)

    def _entry_status_and_size(is_buy, default_size):
        if is_buy:
            if is_stretched:
                return "STRETCHED — BUY", "Half (Stretched)"
            if is_extended:
                return "EXTENDED — BUY", "Half (Extended)"
            if is_below_entry:
                return "PULLBACK — BUY", "Half (Below Entry)"
            if is_weak_rs:
                return "WEAK RS — BUY", "Small (Weak RS)"
            return "IN ENTRY ZONE", default_size
        if is_below_entry:
            return "BELOW ENTRY — WEAK", "Wait Reclaim"
        if is_weak_rs:
            return "WEAK RS — LAGGARD", "Avoid Laggard"
        if is_stretched:
            return "STRETCHED — WAIT BASE", "Wait Base"
        if is_extended:
            return "EXTENDED — WAIT", "Wait Pullback"
        return "IN ENTRY ZONE", default_size

    # Evaluate Action using post-penalty score, exp_net_ret, and softened eff_rr >= 1.0 floor
    if score >= strong_buy_thresh and eff_rr >= 1.0 and exp_net_ret >= 1.5:
        st_lbl, sz_lbl = _entry_status_and_size(True, "Full Size")
        return st_lbl, "STRONG BUY", sz_lbl
    if score >= 65.0 and eff_rr >= 1.0 and exp_net_ret >= 0.5:
        st_lbl, sz_lbl = _entry_status_and_size(True, "Half Size")
        return st_lbl, "BUY", sz_lbl
    if score >= 45.0:
        st_lbl, sz_lbl = _entry_status_and_size(False, "Wait / Small")
        return st_lbl, "HOLD", sz_lbl
    return "WEAK EDGE", "SELL", "Exit / Skip"


def refresh_kite_tokens(conn, timeout=10):
    """
    Failsafe sync of Zerodha's public NSE instrument tokens into KITE_TOKENS.
    Silently preserves any existing table if the network request fails.
    """
    url = "https://api.kite.trade/instruments/NSE"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            csv_text = resp.read().decode("utf-8", errors="replace")
        df = pd.read_csv(io.StringIO(csv_text))
        if df.empty or "tradingsymbol" not in df.columns or "instrument_token" not in df.columns:
            return False
        if "instrument_type" in df.columns:
            eq = df[df["instrument_type"] == "EQ"]
            if not eq.empty:
                df = eq
        elif "segment" in df.columns:
            df = df[df["segment"] == "NSE"]
        out = pd.DataFrame({
            "Symbol": df["tradingsymbol"].astype(str).str.strip().str.upper(),
            "Instrument_Token": pd.to_numeric(df["instrument_token"], errors="coerce"),
        }).dropna(subset=["Symbol", "Instrument_Token"]).drop_duplicates(subset=["Symbol"])
        out["Instrument_Token"] = out["Instrument_Token"].astype(int)
        if not out.empty:
            out.to_sql("KITE_TOKENS", conn, if_exists="replace", index=False)
            return True
    except Exception:
        return False
    return False


def generate_recommendations(db_path, lookback_days=365, table_name="SIGNAL_RECOMMENDATIONS", min_price=10.0):
    """
    Self-learning multi-horizon stock recommendation pipeline.
    - Trains on 2022+ matured SIGNAL_RETURNS (time-decayed, zero-leakage).
    - Outputs recent signals up to `lookback_days` (default 365 = 12 months).
    - Saves SIGNAL_RECOMMENDATIONS, SIGNAL_PERFORMANCE_SUMMARY, and MODEL_PERFORMANCE_LOG.
    """
    conn = sqlite3.connect(db_path)
    try:
        refresh_kite_tokens(conn)
        hist_stats = compute_historical_signal_stats(conn)
        perf_summary_df = build_performance_summary_df(hist_stats)
        if not perf_summary_df.empty:
            perf_summary_df.to_sql("SIGNAL_PERFORMANCE_SUMMARY", conn, if_exists="replace", index=False)

        # Load full 2022+ SIGNAL_RETURNS for self-learning, regime, and post-signal peaks
        try:
            sr_df = pd.read_sql_query("SELECT * FROM SIGNAL_RETURNS WHERE Signal_date >= '2022-01-01'", conn)
            sr_df["Signal_date_dt"] = pd.to_datetime(sr_df["Signal_date"], errors="coerce")
            sr_df["Symbol"] = sr_df["Symbol"].astype(str).str.upper().str.strip()
        except Exception:
            sr_df = pd.DataFrame()

        acc_f, ema_f = _load_leak_free_signal_features(conn)
        sym_lookup = _build_symbol_history_lookup(sr_df)

        # Train self-learning horizon models & run walk-forward audit
        models, audit_df, calibrated_thresholds = _train_and_audit_horizons(sr_df, acc_f, ema_f, sym_lookup)
        if not audit_df.empty:
            audit_df.to_sql("MODEL_PERFORMANCE_LOG", conn, if_exists="replace", index=False)

        # Price, Volume & Live Technical snapshot lookup from STOCK_PRICES
        live_col_map = [
            ("Volume", "Current_Volume"),
            ("High", "Current_High"),
            ("Low", "Current_Low"),
            ("20ema", "Live_EMA20"),
            ("50ema", "Live_EMA50"),
            ("200ema", "Live_EMA200"),
            ("30dv", "Live_30dv"),
            ("Stage2_Trend", "Live_Stage2"),
            ("High_52W", "Live_High_52W"),
            ("Pct_From_52WH", "Live_Pct_From_52WH"),
            ("VCR_10_50", "Live_VCR"),
            ("Prior_12M_Ret", "Live_Prior_12M"),
            ("RSI_21", "Live_RSI21"),
            ("RSI_50", "Live_RSI50"),
            ("RSI21_Cool", "Live_RSI21_Cool"),
            ("AD_Above_EMA50", "Live_AD_Above_EMA50"),
            ("AD_Rising_20d", "Live_AD_Rising_20d"),
            ("AD_OK", "Live_AD_OK"),
            ("CMF_60", "Live_CMF_60"),
            ("UD_Vol_50", "Live_UD_Vol_50"),
            ("Eff_20", "Live_Eff_20"),
            ("Delivery_Pct", "Delivery_Pct"),
            ("Deliv_EMA5", "Deliv_EMA5"),
            ("Deliv_EMA20", "Deliv_EMA20"),
            ("Deliv_EMA50", "Deliv_EMA50"),
            ("Deliv_Spike", "Deliv_Spike"),
        ]
        extra_p_cols = []
        for db_c, alias_c in live_col_map:
            if _has_column(conn, "STOCK_PRICES", db_c):
                extra_p_cols.append(f'"{db_c}" AS {alias_c}')
        extra_p_sql = (", " + ", ".join(extra_p_cols)) if extra_p_cols else ""
        prices_df = pd.read_sql_query(
            f"SELECT UPPER(SYMBOL) AS Symbol, Close AS Current_Price{extra_p_sql}, DATE(Date) AS Price_Date FROM STOCK_PRICES",
            conn,
        ).drop_duplicates(subset=["Symbol"])

        sr_price_map = {}
        sr_peak_map = {}
        sr_usp_map = {}
        sr_usp_date_map = {}
        if not sr_df.empty:
            sr_latest = sr_df.dropna(subset=["current_price"]).sort_values("Signal_date_dt").drop_duplicates(subset=["Symbol"], keep="last")
            sr_price_map = dict(zip(sr_latest["Symbol"], pd.to_numeric(sr_latest["current_price"], errors="coerce")))
            has_usp_col = "Updated_Signal_Price" in sr_df.columns
            for _, r_sr in sr_df.iterrows():
                sdt_s = str(r_sr["Signal_date"])[:10]
                key = (r_sr["Symbol"], sdt_s, str(r_sr["Signal_Type"]))
                sr_peak_map[key] = pd.to_numeric(r_sr.get("ret_sinceSignal_max_price"), errors="coerce")
                if has_usp_col:
                    usp_v = pd.to_numeric(r_sr.get("Updated_Signal_Price"), errors="coerce")
                    if pd.notna(usp_v) and float(usp_v) > 0:
                        sr_usp_map[key] = float(usp_v)
                        sr_usp_date_map[(r_sr["Symbol"], sdt_s)] = float(usp_v)

        details_df = pd.read_sql_query(
            """
            SELECT UPPER(SYMBOL) AS Symbol, COMPANY_NAME AS Company_Name
            FROM STOCK_DETAILS
            WHERE EXCHANGE != 'BSE'
              AND UPDATE_DATE = (SELECT MAX(UPDATE_DATE) FROM STOCK_DETAILS)
            """,
            conn,
        ).drop_duplicates(subset=["Symbol"])

        # Optional Sector Pulse lookup (per-symbol PULSE_INDEX on STOCK_DETAILS + MARKET_PULSE verdicts)
        pulse_index_map = {}
        if _has_column(conn, "STOCK_DETAILS", "PULSE_INDEX"):
            pidx_df = pd.read_sql_query(
                """
                SELECT UPPER(TRIM(SYMBOL)) AS Symbol, MAX(PULSE_INDEX) AS Pulse_Index
                FROM STOCK_DETAILS
                WHERE PULSE_INDEX IS NOT NULL AND TRIM(PULSE_INDEX) != ''
                GROUP BY UPPER(TRIM(SYMBOL))
                """,
                conn,
            )
            pulse_index_map = dict(zip(pidx_df["Symbol"], pidx_df["Pulse_Index"]))

        sector_pulse_map = {}
        try:
            mp_df = pd.read_sql_query(
                "SELECT Index_Name, Verdict, RS_3M_Vs_Nifty500 FROM MARKET_PULSE WHERE Category = 'SECTOR'",
                conn,
            )
            for _, mr in mp_df.iterrows():
                idx_name = str(mr["Index_Name"]).strip()
                verdict = str(mr["Verdict"] or "").strip()
                rs3 = pd.to_numeric(mr.get("RS_3M_Vs_Nifty500"), errors="coerce")
                sector_pulse_map[idx_name] = (verdict, None if pd.isna(rs3) else float(rs3))
        except Exception:
            sector_pulse_map = {}

        # Recent signals up to lookback_days (default 365 = 12 months)
        has_stage = _has_column(conn, "SIGNAL_ACCUMULATION_STEADY", "Signal_Stage")
        has_accum_score = _has_column(conn, "SIGNAL_ACCUMULATION_STEADY", "Accum_Score")
        has_30dv = _has_column(conn, "SIGNAL_ACCUMULATION_STEADY", "30dv")
        has_cmf14 = _has_column(conn, "SIGNAL_ACCUMULATION_STEADY", "CMF_14")
        has_ad_cons = _has_column(conn, "SIGNAL_ACCUMULATION_STEADY", "AD_Consistency")
        has_20ema = _has_column(conn, "SIGNAL_ACCUMULATION_STEADY", "20ema")
        dv_col_sql = ', "30dv" AS Avg_Daily_Vol' if has_30dv else ""
        cmf14_sql = ", CMF_14" if has_cmf14 else ""
        ad_cons_sql = ", AD_Consistency" if has_ad_cons else ""
        ema20_sql = ', "20ema" AS Signal_EMA20' if has_20ema else ""
        acc_df = pd.read_sql_query(
            f"""
            SELECT UPPER(Symbol) AS Symbol,
                   DATE(Date) AS Signal_Date,
                   {"COALESCE(Signal_Stage, 'Accumulation')" if has_stage else "'Accumulation'"} AS Signal_Type,
                   Close AS Signal_Price,
                   RSI,
                   AD_Slope,
                   Avg_Volume_Spike
                   {", Accum_Score" if has_accum_score else ""}
                   {dv_col_sql}
                   {cmf14_sql}
                   {ad_cons_sql}
                   {ema20_sql}
            FROM SIGNAL_ACCUMULATION_STEADY
            WHERE DATE(Date) >= DATE('now', '-{int(lookback_days)} days')
               OR DATE(Date) >= (SELECT DATE(MAX(Date), '-{int(lookback_days)} days') FROM SIGNAL_ACCUMULATION_STEADY)
            """,
            conn,
        )

        ema_df = pd.read_sql_query(
            f"""
            SELECT UPPER(Symbol) AS Symbol,
                   DATE(Date_2) AS Signal_Date,
                   signal_2 AS Signal_Type,
                   Price_2 AS Signal_Price,
                   Vol2,
                   Mom2
            FROM SIGNAL_EMA_CROSS
            WHERE Date_2 IS NOT NULL
              AND (DATE(Date_2) >= DATE('now', '-{int(lookback_days)} days')
                   OR DATE(Date_2) >= (SELECT DATE(MAX(Date_2), '-{int(lookback_days)} days') FROM SIGNAL_EMA_CROSS WHERE Date_2 IS NOT NULL))
            """,
            conn,
        )

        frames = [f for f in [acc_df, ema_df] if not f.empty]
        if not frames:
            empty_df = pd.DataFrame(columns=["Symbol", "Company_Name", "Signal_Type", "Signal_Date", "Confidence_Score", "Action"])
            empty_df.to_sql(table_name, conn, if_exists="replace", index=False)
            return empty_df

        sig_priority = {
            "Steady Accumulation": 0,
            "Early Accumulation": 1,
            "Golden cross": 2,
            "Accumulation": 3,
            "Death cross": 4,
        }
        all_sig = pd.concat(frames, ignore_index=True)
        all_sig["Signal_date_dt"] = pd.to_datetime(all_sig["Signal_Date"], errors="coerce")
        all_sig["_st_prio"] = all_sig["Signal_Type"].map(lambda s: sig_priority.get(str(s).strip(), 5))
        all_sig = all_sig.dropna(subset=["Symbol", "Signal_date_dt"]).sort_values(
            ["Signal_date_dt", "_st_prio"], ascending=[False, True]
        )
        all_sig = all_sig.drop_duplicates(subset=["Symbol"], keep="first").drop(columns=["_st_prio"])

        # Strict cutoff relative to max signal date in DB
        max_dt = all_sig["Signal_date_dt"].max()
        cutoff_dt = max_dt - pd.Timedelta(days=int(lookback_days))
        all_sig = all_sig[all_sig["Signal_date_dt"] >= cutoff_dt].reset_index(drop=True)

        all_sig = all_sig.merge(prices_df, on="Symbol", how="left")
        all_sig = all_sig.merge(details_df, on="Symbol", how="left")

        # Attach signal-day structural features from SIGNAL_RETURNS if available (fallback to live snapshot)
        struct_sr_cols = [
            "Stage2_Trend", "Pct_From_52WH", "VCR_10_50", "Prior_12M_Ret",
            "AD_OK", "CMF_60", "UD_Vol_50", "Eff_20", "RSI21_Cool",
        ]
        if not sr_df.empty:
            avail_sr_s = [c for c in struct_sr_cols if c in sr_df.columns]
            if avail_sr_s:
                sr_feat = sr_df[["Symbol", "Signal_date", "Signal_Type"] + avail_sr_s].copy()
                sr_feat["Signal_Date"] = sr_feat["Signal_date"].astype(str).str[:10]
                sr_feat = sr_feat.drop_duplicates(subset=["Symbol", "Signal_Date", "Signal_Type"])
                all_sig = all_sig.merge(
                    sr_feat.drop(columns=["Signal_date"]),
                    on=["Symbol", "Signal_Type", "Signal_Date"],
                    how="left",
                )
        live_to_sr_fallback = {
            "Stage2_Trend": "Live_Stage2",
            "Pct_From_52WH": "Live_Pct_From_52WH",
            "VCR_10_50": "Live_VCR",
            "Prior_12M_Ret": "Live_Prior_12M",
            "AD_OK": "Live_AD_OK",
            "CMF_60": "Live_CMF_60",
            "UD_Vol_50": "Live_UD_Vol_50",
            "Eff_20": "Live_Eff_20",
            "RSI21_Cool": "Live_RSI21_Cool",
        }
        for scol, lcol in live_to_sr_fallback.items():
            if scol not in all_sig.columns:
                all_sig[scol] = all_sig[lcol] if lcol in all_sig.columns else np.nan
            elif lcol in all_sig.columns:
                all_sig[scol] = all_sig[scol].fillna(all_sig[lcol])

        # Current signal-breadth regime
        regime, breadth_wr = compute_signal_breadth_regime(sr_df, max_dt)
        breadth_series = pd.Series(breadth_wr, index=all_sig.index)

        # Pre-compute model predictions per horizon
        horizon_probs = {}
        horizon_exp = {}
        for h_key, cfg in HORIZON_CONFIG.items():
            X_cur = _extract_feature_matrix(all_sig, sym_lookup, breadth_series, h_key)
            mdl = models.get(h_key)
            probs = predict_proba_model(mdl, X_cur)
            avg_w = mdl["avg_win"] if mdl else cfg["t1_pct"]
            avg_l = mdl["avg_loss"] if mdl else cfg["sl_pct"]
            horizon_probs[h_key] = probs
            horizon_exp[h_key] = probs * avg_w - (1.0 - probs) * avg_l

        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        default_hist = {"win_rate_1m": 40.0, "avg_ret_1m": 0.0, "avg_dd": -15.0, "total_signals": 0, "horizons": {}}
        rows = []

        for pos, (_, r) in enumerate(all_sig.iterrows()):
            sym = str(r["Symbol"])
            st = str(r["Signal_Type"])
            sdt = r["Signal_date_dt"]
            age_days = max(0, int((max_dt - sdt).days))

            sig_p = pd.to_numeric(r.get("Signal_Price"), errors="coerce")
            if pd.isna(sig_p) or sig_p <= 0:
                continue

            raw_sig_p = float(sig_p)
            sig_dt_str = str(r["Signal_Date"])[:10]
            adj_sig_p = sr_usp_map.get((sym, sig_dt_str, st))
            if adj_sig_p is None:
                adj_sig_p = sr_usp_date_map.get((sym, sig_dt_str))
            if adj_sig_p is not None and adj_sig_p > 0:
                sig_p = float(adj_sig_p)
            else:
                sig_p = raw_sig_p

            cur_p = pd.to_numeric(r.get("Current_Price"), errors="coerce")
            if pd.isna(cur_p) or cur_p <= 0:
                cur_p = sr_price_map.get(sym, np.nan)
            if pd.isna(cur_p) or cur_p <= 0:
                cur_p = sig_p

            cur_p = float(cur_p)
            split_ratio = (raw_sig_p / sig_p) if (raw_sig_p > 0 and sig_p > 0) else 1.0

            # Penny-stock filter: exclude stocks below min_price (default ₹10)
            if sig_p < min_price or cur_p < min_price:
                continue

            # Liquidity check: penalize illiquid stocks (< ₹25 Lakh daily traded value)
            dv = pd.to_numeric(r.get("Avg_Daily_Vol"), errors="coerce")
            if pd.isna(dv):
                dv = pd.to_numeric(r.get("Live_30dv"), errors="coerce")
            if pd.isna(dv):
                dv = pd.to_numeric(r.get("Current_Volume"), errors="coerce")
            dv_value = float(dv) * cur_p if pd.notna(dv) and dv > 0 else np.nan
            is_low_liq = bool(pd.notna(dv_value) and dv_value < 2.5e6)
            liq_pen = 8.0 if is_low_liq else 0.0

            # Recent 14d money flow guard: penalize Accumulation signals whose CMF_14 turned negative
            cmf14_val = pd.to_numeric(r.get("CMF_14"), errors="coerce")
            has_neg_flow = bool("Accumulation" in st and pd.notna(cmf14_val) and cmf14_val < 0.0)
            flow_pen = 12.0 if has_neg_flow else 0.0

            ret_pct = round(((cur_p / sig_p) - 1.0) * 100.0, 2)
            live_ema20_raw = pd.to_numeric(r.get("Live_EMA20"), errors="coerce")
            # Defense-in-depth: if a stock split occurred (split_ratio >= 1.5) and Live_EMA20 is still
            # in pre-split scale (>= 1.75x cur_p while cur_p is near post-split sig_p), treat live
            # moving averages / 52W high as unadjusted until the next price refresh repairs them.
            stale_unadj_emas = bool(
                split_ratio >= 1.5
                and pd.notna(live_ema20_raw)
                and float(live_ema20_raw) > 0
                and (float(live_ema20_raw) / cur_p) >= 1.75
                and abs(cur_p - sig_p) / sig_p < 0.35
            )
            if stale_unadj_emas:
                ema20_val = np.nan
            else:
                ema20_val = live_ema20_raw
                if pd.isna(ema20_val) or float(ema20_val) <= 0:
                    sig_ema20 = pd.to_numeric(r.get("Signal_EMA20"), errors="coerce")
                    if pd.notna(sig_ema20) and float(sig_ema20) > 0 and raw_sig_p > 0 and sig_p != raw_sig_p:
                        sig_ema20 = float(sig_ema20) * (sig_p / raw_sig_p)
                    ema20_val = sig_ema20
            pct_above_ema20 = (
                round(((cur_p / float(ema20_val)) - 1.0) * 100.0, 2)
                if pd.notna(ema20_val) and float(ema20_val) > 0
                else np.nan
            )
            if pd.notna(ema20_val) and float(ema20_val) > 0:
                e20 = float(ema20_val)
                entry_low = round(min(sig_p * 0.98, e20 * 0.98) if sig_p < e20 else max(e20 * 0.98, sig_p * 0.96), 2)
                entry_high = round(max(entry_low, min(e20 * 1.08, sig_p * 1.08)), 2)
            else:
                entry_low = round(sig_p * 0.98, 2)
                entry_high = round(sig_p * 1.03, 2)

            # Live structural & trend health checks (v1.4.1)
            live_ema50 = np.nan if stale_unadj_emas else pd.to_numeric(r.get("Live_EMA50"), errors="coerce")
            live_ema200 = np.nan if stale_unadj_emas else pd.to_numeric(r.get("Live_EMA200"), errors="coerce")
            below_50 = pd.notna(live_ema50) and float(live_ema50) > 0 and cur_p < float(live_ema50)
            below_200 = pd.notna(live_ema200) and float(live_ema200) > 0 and cur_p < float(live_ema200)
            live_broken_trend = bool(
                (below_50 and below_200 and ret_pct < 0.0)
                or ((below_50 or below_200) and ret_pct <= -4.0)
            )

            live_high52 = np.nan if stale_unadj_emas else pd.to_numeric(r.get("Live_High_52W"), errors="coerce")
            if stale_unadj_emas:
                pct_from_52wh = np.nan
            elif pd.notna(live_high52) and float(live_high52) > 0:
                pct_from_52wh = round(((cur_p / float(live_high52)) - 1.0) * 100.0, 2)
            else:
                pct_from_52wh = pd.to_numeric(r.get("Live_Pct_From_52WH"), errors="coerce")
                pct_from_52wh = round(float(pct_from_52wh), 2) if pd.notna(pct_from_52wh) else np.nan

            live_stage2 = pd.to_numeric(r.get("Live_Stage2"), errors="coerce")
            if pd.isna(live_stage2):
                live_stage2 = pd.to_numeric(r.get("Stage2_Trend"), errors="coerce")
            live_vcr = pd.to_numeric(r.get("Live_VCR"), errors="coerce")
            if pd.isna(live_vcr):
                live_vcr = pd.to_numeric(r.get("VCR_10_50"), errors="coerce")
            live_rsi50 = pd.to_numeric(r.get("Live_RSI50"), errors="coerce")
            live_ad_ok = pd.to_numeric(r.get("Live_AD_OK"), errors="coerce")
            live_ad_rising = pd.to_numeric(r.get("Live_AD_Rising_20d"), errors="coerce")
            deliv_pct = pd.to_numeric(r.get("Delivery_Pct"), errors="coerce")
            deliv_ema5 = pd.to_numeric(r.get("Deliv_EMA5"), errors="coerce")
            deliv_ema20 = pd.to_numeric(r.get("Deliv_EMA20"), errors="coerce")
            deliv_ema50 = pd.to_numeric(r.get("Deliv_EMA50"), errors="coerce")
            deliv_spike = pd.to_numeric(r.get("Deliv_Spike"), errors="coerce")

            live_struct_adj = 0.0
            if pd.notna(live_stage2):
                live_struct_adj += 3.0 if int(live_stage2) == 1 else -3.0
            if pd.notna(pct_from_52wh):
                if float(pct_from_52wh) >= -10.0:
                    live_struct_adj += 2.5
                elif float(pct_from_52wh) < -25.0:
                    live_struct_adj -= 2.5
            if pd.notna(live_vcr) and float(live_vcr) <= 0.80:
                live_struct_adj += 2.0
            if pd.notna(live_ad_ok) and int(live_ad_ok) == 1:
                live_struct_adj += 2.0
            elif pd.notna(live_ad_rising) and int(live_ad_rising) == 0:
                live_struct_adj -= 2.5
            if pd.notna(live_rsi50) and float(live_rsi50) < 48.0:
                live_struct_adj -= 3.0
            if pd.notna(deliv_pct):
                if float(deliv_pct) >= 50.0:
                    live_struct_adj += 2.0
                elif float(deliv_pct) < 25.0:
                    live_struct_adj -= 2.0

            sector_adj = 0.0
            sector_note = ""
            pulse_idx = pulse_index_map.get(sym, "")
            if pulse_idx and pulse_idx in sector_pulse_map:
                sec_verdict, sec_rs3 = sector_pulse_map[pulse_idx]
                if sec_verdict == "Lean In":
                    sector_adj = 4.0
                    if sec_rs3 is not None and 0.0 <= sec_rs3 <= 5.0:
                        sector_adj += 2.0
                    sector_note = f", Sector: {pulse_idx} Lean In ({sector_adj:+.0f})"
                elif sec_verdict == "Avoid":
                    sector_adj = -6.0
                    sector_note = f", Sector: {pulse_idx} Avoid ({sector_adj:+.0f})"
            live_struct_adj += sector_adj

            dd_pen = min(25.0, abs(ret_pct + 2.0) * 1.5) if ret_pct < -2.0 else 0.0

            archetype_match = int(
                pd.notna(live_stage2) and int(live_stage2) == 1
                and pd.notna(pct_from_52wh) and float(pct_from_52wh) >= -15.0
                and pd.notna(pct_above_ema20) and -2.0 <= float(pct_above_ema20) <= 8.0
                and age_days <= 45
            )

            is_stretched = bool(pd.notna(pct_above_ema20) and float(pct_above_ema20) > 8.0)

            # Soft entry-timing & RS probability penalties (replaces hard HOLD vetoes)
            stretch_pen = min(0.15, max(0.0, (float(pct_above_ema20) - 8.0) * 0.010)) if pd.notna(pct_above_ema20) else 0.0
            ext_pen_prob = min(0.10, max(0.0, (float(ret_pct) - 8.0) * 0.006)) if pd.notna(ret_pct) else 0.0
            up_ext_pen = max(stretch_pen, ext_pen_prob)

            below_ema_pen = min(0.15, max(0.0, (-2.0 - float(pct_above_ema20)) * 0.015)) if pd.notna(pct_above_ema20) else 0.0
            below_zone_pen = (
                min(0.12, max(0.0, (1.0 - cur_p / float(entry_low)) * 100.0) * 0.012)
                if (entry_low > 0 and cur_p < entry_low)
                else 0.0
            )
            below_pen = max(below_ema_pen, below_zone_pen)

            laggard_pen = 0.15 if (pd.notna(pct_from_52wh) and float(pct_from_52wh) < -35.0) else 0.0
            entry_prob_pen = min(0.25, up_ext_pen + below_pen + laggard_pen)

            entry_pen_notes = []
            if up_ext_pen > 0:
                lbl = "Stretched" if is_stretched else "Extended"
                entry_pen_notes.append(f", {lbl} -{up_ext_pen * 100.0:.1f}pp")
            if below_pen > 0:
                entry_pen_notes.append(f", BelowEntry -{below_pen * 100.0:.1f}pp")
            if laggard_pen > 0:
                entry_pen_notes.append(f", WeakRS -{laggard_pen * 100.0:.1f}pp")
            entry_pen_note = "".join(entry_pen_notes)

            # Climax Reversal Danger Flag: extended winner + heavy vol + weak intraday close
            cur_high = pd.to_numeric(r.get("Current_High"), errors="coerce")
            cur_low = pd.to_numeric(r.get("Current_Low"), errors="coerce")
            cur_vol = pd.to_numeric(r.get("Current_Volume"), errors="coerce")
            climax_warn = 0
            if (
                ret_pct >= 15.0
                and pd.notna(cur_high) and pd.notna(cur_low) and cur_high > cur_low > 0
                and pd.notna(dv) and float(dv) > 0 and pd.notna(cur_vol) and float(cur_vol) >= 2.5 * float(dv)
            ):
                off_high = (1.0 - cur_p / float(cur_high)) * 100.0
                close_pos = (cur_p - float(cur_low)) / (float(cur_high) - float(cur_low))
                if off_high >= 5.0 and close_pos <= 0.25:
                    climax_warn = 1

            post_max_p = sr_peak_map.get((sym, str(r["Signal_Date"])[:10], st), np.nan)
            if pd.notna(post_max_p) and split_ratio >= 1.5 and float(post_max_p) / max(sig_p, cur_p) >= split_ratio * 0.75:
                post_max_p = float(post_max_p) / split_ratio

            h_stats_st = hist_stats.get(st, hist_stats.get("Accumulation", default_hist) if "Accumulation" in st else default_hist)
            sym_hist_1m = get_symbol_matured_history(sym_lookup, sym, sdt, st, 30)

            if sym_hist_1m["is_early_to_steady_30d"]:
                seq_tag = "Early → Steady"
                seq_adj = 4.0
            elif sym_hist_1m["is_early_golden_30d"]:
                seq_tag = "Early ↔ Golden"
                seq_adj = 4.0
            elif sym_hist_1m["is_golden_repeat_30d"]:
                seq_tag = "Golden Repeat"
                seq_adj = -8.0
            elif sym_hist_1m["is_over_cluster_60d"]:
                seq_tag = "Over-Clustered"
                seq_adj = -5.0
            elif st == "Golden cross":
                seq_tag = ""
                seq_adj = -3.0
            else:
                seq_tag = ""
                seq_adj = 0.0

            per_h = {}
            for h_key, cfg in HORIZON_CONFIG.items():
                base_prob = float(horizon_probs[h_key][pos])
                prob_w = float(np.clip(base_prob - entry_prob_pen, 0.01, 0.99))
                mdl = models.get(h_key)
                avg_w = mdl["avg_win"] if mdl else cfg["t1_pct"]
                avg_l = mdl["avg_loss"] if mdl else cfg["sl_pct"]
                exp_net = round(float(prob_w * avg_w - (1.0 - prob_w) * avg_l), 2)

                # Signal quality adjustment (stronger weight for Accum_Score & AD_Consistency)
                if "Accumulation" in st:
                    acc_s = pd.to_numeric(r.get("Accum_Score"), errors="coerce")
                    ad_c = pd.to_numeric(r.get("AD_Consistency"), errors="coerce")
                    qual_adj = (float(acc_s) - 50.0) * 0.45 if pd.notna(acc_s) else 0.0
                    if pd.notna(ad_c):
                        qual_adj += float(np.clip((float(ad_c) - 0.65) * 20.0, -5.0, 8.0))
                else:
                    vol2 = pd.to_numeric(r.get("Vol2"), errors="coerce")
                    qual_adj = float(np.clip((vol2 - 1.5) * 4.0, -4.0, 8.0)) if pd.notna(vol2) else 0.0

                # Smooth multi-horizon freshness weighting (1M / 2M / 3M / 6M)
                fresh_adj = _compute_freshness_adj(age_days, h_key)

                # Regime guard: protect capital on 1M when breadth is COLD
                regime_adj = 0.0
                if regime == "COLD" and h_key == "1M":
                    regime_adj = -6.0
                elif regime == "NEUTRAL" and h_key == "1M":
                    regime_adj = -2.0

                sym_hist_h = get_symbol_matured_history(sym_lookup, sym, sdt, st, cfg["days"])
                levels = _calibrate_stock_levels(sig_p, h_key, h_stats_st, sym_hist_h)

                # Soft R:R penalty between 1.0 and 1.5 (replaces hard 1.5 cliff)
                if cur_p > levels["sl_price"] and levels["t1_price"] > cur_p:
                    live_rr = (levels["t1_price"] - cur_p) / (cur_p - levels["sl_price"])
                    eff_rr = min(float(levels["rr_ratio"]), float(live_rr))
                else:
                    eff_rr = float(levels["rr_ratio"])
                rr_pen = min(10.0, max(0.0, (1.5 - eff_rr) * 20.0))

                # Smooth asymptotic S-curve scoring (eliminates 100.0 clumping)
                raw_z = (
                    (exp_net * 0.40)
                    + (qual_adj * 0.08)
                    + (fresh_adj * 0.09)
                    + (live_struct_adj * 0.08)
                    + (regime_adj * 0.08)
                    + (seq_adj * 0.07)
                    - (dd_pen * 0.10)
                    - (liq_pen * 0.06)
                    - (flow_pen * 0.08)
                    - (rr_pen * 0.08)
                )
                score_h = round(float(np.clip(98.0 / (1.0 + np.exp(-raw_z)), 2.0, 98.0)), 1)

                sb_thresh = calibrated_thresholds.get(h_key, 80.0)
                status_h, action_h, size_h = evaluate_live_status_and_action(
                    signal_type=st,
                    score=score_h,
                    exp_net_ret=exp_net,
                    signal_price=sig_p,
                    current_price=cur_p,
                    entry_zone_high=entry_high,
                    t1_price=levels["t1_price"],
                    sl_price=levels["sl_price"],
                    trail_pct=levels["trail_pct"],
                    rr_ratio=levels["rr_ratio"],
                    days_since_signal=age_days,
                    max_hold_days=levels["max_hold_days"],
                    post_max_price=post_max_p,
                    strong_buy_thresh=sb_thresh,
                    is_stretched=is_stretched,
                    entry_zone_low=entry_low,
                    live_broken_trend=live_broken_trend,
                    pct_from_52wh=None if pd.isna(pct_from_52wh) else float(pct_from_52wh),
                    pct_above_ema20=None if pd.isna(pct_above_ema20) else float(pct_above_ema20),
                )
                if is_low_liq and action_h == "STRONG BUY":
                    action_h = "BUY"
                    size_h = "Half (Low Liq)"
                if has_neg_flow and action_h == "STRONG BUY":
                    action_h = "BUY"
                    size_h = "Half (Weak 14d Flow)"

                per_h[h_key] = {
                    "score": score_h,
                    "prob": round(prob_w * 100.0, 1),
                    "exp_net": exp_net,
                    "status": status_h,
                    "action": action_h,
                    "size": size_h,
                    **levels,
                }

            # Pick Best_Horizon (highest score, tie-break 6M > 3M > 1M)
            best_h = max(["6M", "3M", "1M"], key=lambda k: per_h[k]["score"])
            best = per_h[best_h]

            prior_str = f", {sym_hist_1m['prior_n']} prior sigs" if sym_hist_1m["prior_n"] > 0 else ""
            conf_str = f", {seq_tag}" if seq_tag else (", Confluence" if sym_hist_1m["has_confluence_14d"] else "")
            rationale = (
                f"{st} | Best {best_h} (Exp {best['exp_net']:+.1f}%, {best['status']}, "
                f"{age_days}d ago{prior_str}{conf_str}{sector_note}{entry_pen_note})"
            )

            rows.append({
                "Symbol": sym,
                "Company_Name": r.get("Company_Name") or sym,
                "Signal_Type": st,
                "Signal_Date": str(r["Signal_Date"])[:10],
                "Days_Since_Signal": age_days,
                "Signal_Price": round(sig_p, 2),
                "Entry_Zone_Low": entry_low,
                "Entry_Zone_High": entry_high,
                "EMA20_Price": round(float(ema20_val), 2) if pd.notna(ema20_val) and float(ema20_val) > 0 else None,
                "Pct_Above_EMA20": None if pd.isna(pct_above_ema20) else float(pct_above_ema20),
                "Climax_Warning": climax_warn,
                "Sequence_Tag": seq_tag,
                "Current_Price": round(cur_p, 2),
                "Return_Since_Signal_Pct": ret_pct,
                "Best_Horizon": best_h,
                "Confidence_Score": best["score"],
                "Action": best["action"],
                "Trade_Status": best["status"],
                "Target1_Price": best["t1_price"],
                "Expected_Profit_Pct": best["t1_pct"],
                "Stop_Loss_Price": best["sl_price"],
                "Expected_Loss_Pct": -best["sl_pct"],
                "Trail_Stop_Pct": best["trail_pct"],
                "RR_Ratio": best["rr_ratio"],
                "Max_Hold_Days": best["max_hold_days"],
                "Expected_Net_Return_Pct": best["exp_net"],
                "Prob_Profit_Pct": best["prob"],
                "Position_Size_Hint": best["size"],
                # Per-horizon fields in strict 1M / 3M / 6M order
                "Score_1M": per_h["1M"]["score"],
                "Score_3M": per_h["3M"]["score"],
                "Score_6M": per_h["6M"]["score"],
                "Action_1M": per_h["1M"]["action"],
                "Action_3M": per_h["3M"]["action"],
                "Action_6M": per_h["6M"]["action"],
                "Status_1M": per_h["1M"]["status"],
                "Status_3M": per_h["3M"]["status"],
                "Status_6M": per_h["6M"]["status"],
                "Target1_1M": per_h["1M"]["t1_price"],
                "Target1_3M": per_h["3M"]["t1_price"],
                "Target1_6M": per_h["6M"]["t1_price"],
                "SL_1M": per_h["1M"]["sl_price"],
                "SL_3M": per_h["3M"]["sl_price"],
                "SL_6M": per_h["6M"]["sl_price"],
                "Exp_Net_1M": per_h["1M"]["exp_net"],
                "Exp_Net_3M": per_h["3M"]["exp_net"],
                "Exp_Net_6M": per_h["6M"]["exp_net"],
                "Prior_Signals_Count": sym_hist_1m["prior_n"],
                "Market_Breadth_Regime": regime,
                "Breadth_WR_1M_Pct": breadth_wr,
                "Stage2_Trend": None if pd.isna(live_stage2) else int(live_stage2),
                "Pct_From_52WH": None if pd.isna(pct_from_52wh) else float(pct_from_52wh),
                "VCR_10_50": None if pd.isna(live_vcr) else round(float(live_vcr), 2),
                "Live_RSI50": None if pd.isna(live_rsi50) else round(float(live_rsi50), 1),
                "AD_Trend_Up": None if pd.isna(live_ad_rising) else int(live_ad_rising),
                "Delivery_Pct": None if pd.isna(deliv_pct) else round(float(deliv_pct), 1),
                "Deliv_EMA5": None if pd.isna(deliv_ema5) else round(float(deliv_ema5), 1),
                "Deliv_EMA20": None if pd.isna(deliv_ema20) else round(float(deliv_ema20), 1),
                "Deliv_EMA50": None if pd.isna(deliv_ema50) else round(float(deliv_ema50), 1),
                "Deliv_Spike": None if pd.isna(deliv_spike) else round(float(deliv_spike), 2),
                "Archetype_Match": archetype_match,
                # Backwards-compatible summary fields
                "Hist_Win_Rate_1M_Pct": h_stats_st["win_rate_1m"],
                "Hist_Avg_1M_Pct": h_stats_st["avg_ret_1m"],
                "Hist_Avg_DD_Pct": h_stats_st["avg_dd"],
                "Rationale": rationale,
                "Updated_At": now_str,
            })

        rec_df = pd.DataFrame(rows)
        if not rec_df.empty:
            # Top 5% cap of actionable BUY/STRONG BUY setups (including ultra-strong soft-penalized setups)
            actionable_count = int(rec_df["Action"].isin(["STRONG BUY", "BUY"]).sum())
            sb_cap = max(1, int(np.ceil(0.05 * actionable_count)))
            sb_idx = rec_df[rec_df["Action"] == "STRONG BUY"].sort_values(
                ["Confidence_Score", "Expected_Net_Return_Pct", "Days_Since_Signal"],
                ascending=[False, False, True],
            ).index.tolist()
            if len(sb_idx) > sb_cap:
                excess_idx = sb_idx[sb_cap:]
                rec_df.loc[excess_idx, "Action"] = "BUY"
                rec_df.loc[excess_idx, "Position_Size_Hint"] = "Half Size"
                for idx in excess_idx:
                    bh = rec_df.at[idx, "Best_Horizon"]
                    col_h = f"Action_{bh}"
                    if col_h in rec_df.columns:
                        rec_df.at[idx, col_h] = "BUY"

            # Assign strict Priority_Rank (1, 2, 3...) to actionable BUY / STRONG BUY picks
            rec_df["Priority_Rank"] = pd.NA
            actionable_mask = rec_df["Action"].isin(["STRONG BUY", "BUY"])
            if actionable_mask.any():
                act_df = rec_df.loc[actionable_mask].copy()
                act_df["_is_sb"] = (act_df["Action"] == "STRONG BUY").astype(int)
                act_sorted_idx = act_df.sort_values(
                    ["_is_sb", "Confidence_Score", "Expected_Net_Return_Pct", "Days_Since_Signal"],
                    ascending=[False, False, False, True],
                ).index
                rec_df.loc[act_sorted_idx, "Priority_Rank"] = np.arange(1, len(act_sorted_idx) + 1)

            rec_df["_rank_sort"] = pd.to_numeric(rec_df["Priority_Rank"], errors="coerce").fillna(999999)
            rec_df = rec_df.sort_values(
                ["_rank_sort", "Confidence_Score", "Signal_Date"],
                ascending=[True, False, False],
            ).drop(columns=["_rank_sort"]).reset_index(drop=True)

        rec_df.to_sql(table_name, conn, if_exists="replace", index=False)
        return rec_df
    finally:
        conn.close()
