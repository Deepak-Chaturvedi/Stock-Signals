"""Read-only versioned backtest benchmark runner.

Records OOS walk-forward audit metrics and Full 4Y + Choppy 2Y MTM portfolio
simulation metrics against the current git tag/commit into ``tests/backtests/``
(untracked by git).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import glob
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommendation_engine import (
    BULLISH_TYPES,
    COST_PCT,
    HALF_LIFE_DAYS,
    HORIZON_CONFIG,
    _build_symbol_history_lookup,
    _compute_breadth_series_for_df,
    _extract_feature_matrix,
    _load_leak_free_signal_features,
    fit_logistic_model,
    predict_proba_model,
)

DB_PATH = ROOT_DIR / "data" / "stocks.db"
OUT_DIR = ROOT_DIR / "tests" / "backtests"
CACHE_GLOB = str(ROOT_DIR / "data" / "backups" / "backfill_cache" / "batch_*.pkl")
DELIV_PKL = ROOT_DIR / "data" / "backups" / "delivery_signal_features.pkl"

DELIV_FEATURES = [
    "deliv_pct_z",
    "deliv_ema20_z",
    "deliv_ema50_z",
    "deliv_spike_z",
    "deliv_5_50_z",
]

SECTOR_FEATURES = [
    "sec_rs_1m_z",
    "sec_rs_3m_z",
    "sec_vs_ema50_z",
    "sec_lean_in",
    "sec_avoid",
]


def _attach_historical_sector_features(conn: sqlite3.Connection, bull_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal historical Sector RS & Verdict features from MARKET_INDEX_HISTORY + STOCK_DETAILS."""
    sd_cols = {r[1] for r in conn.execute("PRAGMA table_info(STOCK_DETAILS)").fetchall()}
    if "PULSE_INDEX" not in sd_cols:
        return bull_df.copy()

    sec_map_df = pd.read_sql_query(
        """
        SELECT UPPER(TRIM(SYMBOL)) AS Symbol, MAX(PULSE_INDEX) AS PULSE_INDEX
        FROM STOCK_DETAILS
        WHERE PULSE_INDEX IS NOT NULL AND PULSE_INDEX != ''
        GROUP BY UPPER(TRIM(SYMBOL))
        """,
        conn,
    )
    mh = pd.read_sql_query(
        """
        SELECT Index_Name, DATE(Date) AS DateStr, Close
        FROM MARKET_INDEX_HISTORY
        WHERE (Index_Name = 'Nifty 500' OR Category = 'SECTOR') AND Close IS NOT NULL
        ORDER BY Index_Name, DateStr ASC
        """,
        conn,
    )
    if sec_map_df.empty or mh.empty:
        return bull_df.copy()

    # Build Nifty 500 baseline 1M / 3M returns
    n500 = mh[mh["Index_Name"] == "Nifty 500"].sort_values("DateStr").drop_duplicates("DateStr").copy()
    n500_c = pd.to_numeric(n500["Close"], errors="coerce")
    n500["n500_r1m"] = (n500_c / n500_c.shift(21) - 1.0) * 100.0
    n500["n500_r3m"] = (n500_c / n500_c.shift(63) - 1.0) * 100.0
    n500_lookup = n500[["DateStr", "n500_r1m", "n500_r3m"]].copy()

    # Per-index causal time-series lookup
    idx_panels = {}
    for idx_name, grp in mh[mh["Index_Name"] != "Nifty 500"].groupby("Index_Name"):
        g = grp.sort_values("DateStr").drop_duplicates("DateStr").copy()
        c = pd.to_numeric(g["Close"], errors="coerce")
        e50 = c.ewm(span=50, adjust=False).mean()
        e200 = c.ewm(span=200, adjust=False).mean()
        g["sec_vs_e50"] = (c / e50 - 1.0) * 100.0
        g["sec_r1m"] = (c / c.shift(21) - 1.0) * 100.0
        g["sec_r3m"] = (c / c.shift(63) - 1.0) * 100.0
        g["trend"] = np.where((c > e50) & (c > e200), "Upward", np.where((c < e50) & (c < e200), "Downward", "Sideways"))
        g = g.merge(n500_lookup, on="DateStr", how="left")
        g["n500_r1m"] = g["n500_r1m"].ffill().fillna(0.0)
        g["n500_r3m"] = g["n500_r3m"].ffill().fillna(0.0)
        g["sec_rs_1m"] = g["sec_r1m"] - g["n500_r1m"]
        g["sec_rs_3m"] = g["sec_r3m"] - g["n500_r3m"]
        verdict = np.where(
            (g["trend"] == "Upward") & ((g["sec_rs_1m"] >= 0) | (g["sec_rs_3m"] >= 0)),
            "Lean In",
            np.where(
                (g["trend"] == "Downward") & ((g["sec_rs_1m"] < 0) | (g["sec_rs_3m"] < 0)),
                "Avoid",
                "Neutral",
            ),
        )
        g["verdict"] = verdict
        idx_panels[idx_name] = (
            g["DateStr"].values,
            g["sec_rs_1m"].values,
            g["sec_rs_3m"].values,
            g["sec_vs_e50"].values,
            g["verdict"].values,
        )

    out = bull_df.merge(sec_map_df, on="Symbol", how="left")
    rs1_arr = np.full(len(out), np.nan)
    rs3_arr = np.full(len(out), np.nan)
    ve50_arr = np.full(len(out), np.nan)
    verd_arr = np.full(len(out), "Unmapped", dtype=object)

    pi_vals = out["PULSE_INDEX"].values
    dt_vals = out["Signal_date_str"].values
    for i in range(len(out)):
        pi = pi_vals[i]
        if not isinstance(pi, str) or pi not in idx_panels:
            continue
        dts, r1, r3, v50, vd = idx_panels[pi]
        pos = np.searchsorted(dts, dt_vals[i], side="right") - 1
        if pos < 0:
            continue
        rs1_arr[i] = r1[pos]
        rs3_arr[i] = r3[pos]
        ve50_arr[i] = v50[pos]
        verd_arr[i] = vd[pos]

    out["Sec_RS_1M"] = rs1_arr
    out["Sec_RS_3M"] = rs3_arr
    out["Sec_Pct_Vs_EMA50"] = ve50_arr
    out["Sec_Verdict"] = verd_arr
    out["Sec_Lean_In"] = (verd_arr == "Lean In").astype(float)
    out["Sec_Avoid"] = (verd_arr == "Avoid").astype(float)
    return out

V140_FEATURES = [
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
]


def _git_info() -> tuple:
    try:
        tag = subprocess.check_output(
            ["git", "describe", "--tags", "--always"], cwd=str(ROOT_DIR), stderr=subprocess.DEVNULL
        ).decode().strip()
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT_DIR), stderr=subprocess.DEVNULL
        ).decode().strip()
        return tag or commit, commit
    except Exception:
        return "untagged", "unknown"


def _load_daily_close_panel() -> dict:
    panel = {}
    for bf in sorted(glob.glob(CACHE_GLOB)):
        raw = pd.read_pickle(bf)
        if raw is None or raw.empty:
            continue
        df = raw[["Date", "Ticker", "Close"]].dropna().copy()
        df["Symbol"] = df["Ticker"].astype(str).str.replace(".NS", "", regex=False).str.strip().str.upper()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"])
        for sym, g in df.groupby("Symbol"):
            g = g.sort_values("Date").drop_duplicates(subset=["Date"])
            panel[sym] = (g["Date"].values, pd.to_numeric(g["Close"], errors="coerce").values)
    return panel


def _zscore_series(s: pd.Series, fill_val: float = 0.0) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    mu = num.mean()
    sd = num.std()
    if pd.isna(sd) or sd <= 1e-9:
        return pd.Series(fill_val, index=s.index, dtype=float)
    return ((num - mu) / sd).fillna(fill_val).clip(-3.0, 3.0)


def _bucket_stats(df: pd.DataFrame, col: str, bins: list, labels: list) -> list[dict]:
    sub = df.dropna(subset=[col, "pnl"]).copy()
    sub["_bucket"] = pd.cut(pd.to_numeric(sub[col], errors="coerce"), bins=bins, labels=labels, right=False)
    out = []
    for lbl in labels:
        g = sub[sub["_bucket"] == lbl]["pnl"].values
        if len(g) == 0:
            continue
        w, l = g[g > 0], g[g <= 0]
        pf = round(float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 2.0, 2)
        out.append({
            "bucket": lbl,
            "n": len(g),
            "win_pct": round(float(np.mean(g > 0) * 100.0), 1),
            "exp_pct": round(float(np.mean(g)), 2),
            "pf": pf,
        })
    return out


def _run_oos_and_mtm(
    bull_df: pd.DataFrame,
    sym_lookup: dict,
    breadth_s: pd.Series,
    close_panel: dict,
    feature_subset: list | None = None,
    apply_v141_gates: bool = True,
    add_delivery_features: bool = False,
    min_deliv_ema20: float | None = None,
    add_sector_features: bool = False,
    exclude_avoid_sector: bool = False,
    sector_nudge: dict | None = None,
) -> dict:
    cfg = HORIZON_CONFIG["6M"]
    sub = bull_df.dropna(subset=["ret_6m"]).sort_values("Signal_date_dt").copy()
    dd = pd.to_numeric(sub["ret_6m_dd"], errors="coerce")
    ret = pd.to_numeric(sub["ret_6m"], errors="coerce")
    pnls = np.where(dd.notna() & (dd <= -cfg["sl_pct"]), -cfg["sl_pct"], ret) - COST_PCT
    y = (pnls > 0).astype(float)

    X_all = _extract_feature_matrix(sub, sym_lookup, breadth_s.loc[sub.index], "6M")
    if feature_subset is not None:
        X_all = X_all[feature_subset]
    if add_delivery_features:
        # Strictly fit z-score mean/std on training split only (leak-free)
        split_tmp = int(len(sub) * 0.60)
        for raw_c, feat_c in (
            ("Deliv_Pct", "deliv_pct_z"),
            ("Deliv_EMA20", "deliv_ema20_z"),
            ("Deliv_EMA50", "deliv_ema50_z"),
            ("Deliv_Spike", "deliv_spike_z"),
            ("Deliv_5_50", "deliv_5_50_z"),
        ):
            num = pd.to_numeric(sub[raw_c], errors="coerce") if raw_c in sub.columns else pd.Series(np.nan, index=sub.index)
            tr_num = num.iloc[:split_tmp]
            mu = float(tr_num.mean()) if tr_num.notna().any() else 0.0
            sd = float(tr_num.std()) if tr_num.notna().sum() > 1 else 1.0
            if not np.isfinite(sd) or sd <= 1e-9:
                sd = 1.0
            X_all[feat_c] = ((num - mu) / sd).fillna(0.0).clip(-3.0, 3.0)
    if add_sector_features:
        split_tmp = int(len(sub) * 0.60)
        for raw_c, feat_c in (
            ("Sec_RS_1M", "sec_rs_1m_z"),
            ("Sec_RS_3M", "sec_rs_3m_z"),
            ("Sec_Pct_Vs_EMA50", "sec_vs_ema50_z"),
        ):
            num = pd.to_numeric(sub[raw_c], errors="coerce") if raw_c in sub.columns else pd.Series(np.nan, index=sub.index)
            tr_num = num.iloc[:split_tmp]
            mu = float(tr_num.mean()) if tr_num.notna().any() else 0.0
            sd = float(tr_num.std()) if tr_num.notna().sum() > 1 else 1.0
            if not np.isfinite(sd) or sd <= 1e-9:
                sd = 1.0
            X_all[feat_c] = ((num - mu) / sd).fillna(0.0).clip(-3.0, 3.0)
        X_all["sec_lean_in"] = pd.to_numeric(sub.get("Sec_Lean_In", 0.0), errors="coerce").fillna(0.0)
        X_all["sec_avoid"] = pd.to_numeric(sub.get("Sec_Avoid", 0.0), errors="coerce").fillna(0.0)

    max_dt = sub["Signal_date_dt"].max()
    age_days = np.maximum(0.0, (max_dt - sub["Signal_date_dt"]).dt.days.values.astype(float))
    weights = np.power(0.5, age_days / HALF_LIFE_DAYS)

    split_idx = int(len(sub) * 0.60)
    wf_model = fit_logistic_model(X_all.iloc[:split_idx], y[:split_idx], weights[:split_idx], l2_reg=3.0)
    oos_df = sub.iloc[split_idx:].copy()
    oos_pnls = pnls[split_idx:]
    oos_probs = predict_proba_model(wf_model, X_all.iloc[split_idx:])
    full_probs = predict_proba_model(wf_model, X_all)

    if sector_nudge and "Sec_Verdict" in sub.columns:
        lean_boost = float(sector_nudge.get("lean_in", 0.0))
        sweet_boost = float(sector_nudge.get("sweet_spot", 0.0))
        avoid_pen = float(sector_nudge.get("avoid", 0.0))

        def _compute_nudge(df_part: pd.DataFrame) -> np.ndarray:
            v = df_part["Sec_Verdict"].values
            rs3 = pd.to_numeric(df_part.get("Sec_RS_3M", np.nan), errors="coerce").values
            nudge = np.zeros(len(df_part), dtype=float)
            lean_mask = v == "Lean In"
            avoid_mask = v == "Avoid"
            nudge[lean_mask] += lean_boost
            if sweet_boost != 0.0:
                sweet_mask = lean_mask & np.isfinite(rs3) & (rs3 >= 0.0) & (rs3 <= 5.0)
                nudge[sweet_mask] += sweet_boost
            nudge[avoid_mask] += avoid_pen
            return nudge

        full_probs = np.clip(full_probs + _compute_nudge(sub), 0.01, 0.99)
        oos_probs = np.clip(oos_probs + _compute_nudge(oos_df), 0.01, 0.99)

    oos_df["prob"] = oos_probs
    oos_df["pnl"] = oos_pnls

    if apply_v141_gates and "Stage2_Trend" in oos_df.columns:
        gate_mask = (
            (pd.to_numeric(oos_df["Stage2_Trend"], errors="coerce").fillna(0) == 1)
            & (pd.to_numeric(oos_df["Pct_From_52WH"], errors="coerce").fillna(-99) >= -20.0)
        )
        if min_deliv_ema20 is not None and "Deliv_EMA20" in oos_df.columns:
            gate_mask = gate_mask & (pd.to_numeric(oos_df["Deliv_EMA20"], errors="coerce").fillna(0) >= min_deliv_ema20)
        if exclude_avoid_sector and "Sec_Verdict" in oos_df.columns:
            gate_mask = gate_mask & (oos_df["Sec_Verdict"] != "Avoid")
        gated = oos_df[gate_mask]
    else:
        gated = oos_df

    top_n = max(1, int(len(gated) * 0.20))
    top_df = gated.sort_values("prob", ascending=False).head(top_n)
    tp = top_df["pnl"].values
    tw = tp[tp > 0]
    tl = tp[tp <= 0]
    oos_wr = round(float(np.mean(tp > 0) * 100.0), 1)
    oos_exp = round(float(np.mean(tp)), 2)
    oos_pf = round(float(tw.sum() / abs(tl.sum())) if len(tl) and tl.sum() != 0 else 2.0, 2)

    # Full-sample probability ranking for MTM simulation (2022-2026 & 2025-2026)
    sub["prob"] = full_probs
    if apply_v141_gates and "Stage2_Trend" in sub.columns:
        elig = (
            (pd.to_numeric(sub["Stage2_Trend"], errors="coerce").fillna(0) == 1)
            & (pd.to_numeric(sub["Pct_From_52WH"], errors="coerce").fillna(-99) >= -25.0)
        )
        if min_deliv_ema20 is not None and "Deliv_EMA20" in sub.columns:
            elig = elig & (pd.to_numeric(sub["Deliv_EMA20"], errors="coerce").fillna(0) >= min_deliv_ema20)
        if exclude_avoid_sector and "Sec_Verdict" in sub.columns:
            elig = elig & (sub["Sec_Verdict"] != "Avoid")
        sub["eligible"] = elig
    else:
        sub["eligible"] = True

    deliv_coefs = {}
    sector_coefs = {}
    if isinstance(wf_model, dict) and "weights" in wf_model:
        cols = wf_model.get("features", list(X_all.columns))
        ws = wf_model["weights"]
        for c, w in zip(cols, ws):
            if add_delivery_features and c in DELIV_FEATURES:
                deliv_coefs[c] = round(float(w), 4)
            if add_sector_features and c in SECTOR_FEATURES:
                sector_coefs[c] = round(float(w), 4)

    def _sim_mtm(start_date: str) -> dict:
        cand = sub[(sub["Signal_date_dt"] >= pd.Timestamp(start_date)) & sub["eligible"]].copy()
        if cand.empty:
            return {"tot_ret": 0.0, "cagr": 0.0, "max_dd": 0.0, "trades": 0, "win_rate": 0.0, "pf": 0.0}

        # Top 20% probability threshold from training split
        p_cut = float(np.quantile(oos_probs, 0.80))
        cand = cand[cand["prob"] >= p_cut].sort_values(["Signal_date_dt", "prob"], ascending=[True, False])

        # Weekly rebalance MTM over 2022-2026 / 2025-2026
        all_dates = sorted({d for d in cand["Signal_date_dt"].dt.normalize().unique()})
        if not all_dates:
            return {"tot_ret": 0.0, "cagr": 0.0, "max_dd": 0.0, "trades": 0, "win_rate": 0.0, "pf": 0.0}

        capital = 5000000.0
        cash = capital
        positions = {}
        closed_pnls = []
        eq_curve = [capital]

        cand_by_dt = {dt: g for dt, g in cand.groupby(cand["Signal_date_dt"].dt.normalize())}
        min_d, max_d = all_dates[0], sub["Signal_date_dt"].max()
        cal_days = pd.date_range(min_d, max_d, freq="B")

        for cur_d in cal_days:
            c64 = np.datetime64(cur_d)
            # Mark-to-market & Trail15 exit checks
            to_close = []
            for sym, pos in positions.items():
                if sym not in close_panel:
                    continue
                dts, cls = close_panel[sym]
                idx = np.searchsorted(dts, c64, side="right") - 1
                if idx < 0:
                    continue
                px = float(cls[idx])
                pos["cur"] = px
                pos["peak"] = max(pos["peak"], px)
                stop = max(pos["entry"] * 0.85, pos["peak"] * 0.85)
                if px <= stop or (cur_d - pos["dt"]).days >= 180:
                    to_close.append((sym, px))
            for sym, px in to_close:
                pos = positions.pop(sym)
                gross = pos["qty"] * px
                net = gross * (1.0 - COST_PCT / 100.0)
                pnl_pct = ((px / pos["entry"]) - 1.0) * 100.0 - COST_PCT
                closed_pnls.append(pnl_pct)
                cash += net

            # Enter new ₹50K pilot positions (max 25 open)
            if cur_d in cand_by_dt:
                for _, row in cand_by_dt[cur_d].iterrows():
                    sym = row["Symbol"]
                    if sym in positions or len(positions) >= 25 or sym not in close_panel:
                        continue
                    dts, cls = close_panel[sym]
                    idx = np.searchsorted(dts, c64, side="right") - 1
                    if idx < 0:
                        continue
                    px = float(cls[idx])
                    if px <= 10.0:
                        continue
                    alloc = min(50000.0, cash * 0.98)
                    if alloc < 10000.0:
                        continue
                    qty = int(alloc / px)
                    if qty <= 0:
                        continue
                    cash -= qty * px
                    positions[sym] = {"qty": qty, "entry": px, "cur": px, "peak": px, "dt": cur_d}

            mtm = cash + sum(p["qty"] * p["cur"] for p in positions.values())
            eq_curve.append(mtm)

        eq = np.array(eq_curve, dtype=float)
        peaks = np.maximum.accumulate(eq)
        dds = (eq / peaks - 1.0) * 100.0
        years = max(0.25, (cal_days[-1] - cal_days[0]).days / 365.25)
        tot_ret = (eq[-1] / capital - 1.0) * 100.0
        cagr = ((eq[-1] / capital) ** (1.0 / years) - 1.0) * 100.0
        cp = np.array(closed_pnls, dtype=float) if closed_pnls else np.array([0.0])
        cw, cl = cp[cp > 0], cp[cp <= 0]
        pf = float(cw.sum() / abs(cl.sum())) if len(cl) and cl.sum() != 0 else 2.0
        return {
            "tot_ret": round(tot_ret, 1),
            "cagr": round(cagr, 1),
            "max_dd": round(float(np.min(dds)), 1),
            "trades": len(closed_pnls),
            "win_rate": round(float(np.mean(cp > 0) * 100.0), 1) if closed_pnls else 0.0,
            "pf": round(pf, 2),
        }

    return {
        "oos_top20_n": len(top_df),
        "oos_wr": oos_wr,
        "oos_exp": oos_exp,
        "oos_pf": oos_pf,
        "mtm_4y": _sim_mtm("2022-01-01"),
        "mtm_2y": _sim_mtm("2025-01-01"),
        "deliv_coefs": deliv_coefs,
        "sector_coefs": sector_coefs,
    }


def run_benchmark(
    label: str = "",
    compare_v140: bool = True,
    test_delivery: bool = False,
    test_sector: bool = False,
    test_sector_weights: bool = False,
) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag, commit = _git_info()
    run_label = label or tag
    today = datetime.date.today().strftime("%Y-%m-%d")

    conn = sqlite3.connect(str(DB_PATH))
    try:
        sr_df = pd.read_sql_query("SELECT * FROM SIGNAL_RETURNS WHERE Signal_date >= '2022-01-01'", conn)
        sr_df["Signal_date_dt"] = pd.to_datetime(sr_df["Signal_date"], errors="coerce")
        sr_df["Symbol"] = sr_df["Symbol"].astype(str).str.upper().str.strip()
        acc_f, ema_f = _load_leak_free_signal_features(conn)
        try:
            audit_df = pd.read_sql_query("SELECT * FROM MODEL_PERFORMANCE_LOG", conn)
        except Exception:
            audit_df = pd.DataFrame()
    finally:
        conn.close()

    sym_lookup = _build_symbol_history_lookup(sr_df)
    bull = sr_df[sr_df["Signal_Type"].isin(BULLISH_TYPES)].copy()
    bull["Signal_date_str"] = bull["Signal_date_dt"].dt.strftime("%Y-%m-%d")
    if not acc_f.empty:
        bull = bull.merge(acc_f, left_on=["Symbol", "Signal_date_str"], right_on=["Symbol", "Signal_date"], how="left", suffixes=("", "_acc"))
    if not ema_f.empty:
        bull = bull.merge(ema_f, left_on=["Symbol", "Signal_date_str"], right_on=["Symbol", "Signal_date"], how="left", suffixes=("", "_ema"))
    breadth_s = _compute_breadth_series_for_df(bull)

    close_panel = _load_daily_close_panel()

    bucket_sections = []
    deliv_coefs = {}
    results = []
    if compare_v140:
        r140 = _run_oos_and_mtm(bull, sym_lookup, breadth_s, close_panel, feature_subset=V140_FEATURES, apply_v141_gates=False)
        results.append(("v1.4.0-baseline", r140))

    r141 = _run_oos_and_mtm(bull, sym_lookup, breadth_s, close_panel, feature_subset=None, apply_v141_gates=True)
    results.append(("v1.4.1-current" if test_delivery else run_label, r141))

    if test_delivery:
        if not DELIV_PKL.exists():
            raise FileNotFoundError(f"Delivery features not found: {DELIV_PKL}")
        ddf = pd.read_pickle(DELIV_PKL)
        bull_d = bull.merge(ddf, on=["Symbol", "Signal_date_str"], how="left")
        cov_mat = bull_d.dropna(subset=["ret_6m"])["Deliv_EMA20"].notna().mean() * 100.0
        print(f"Delivery coverage on matured bullish ret_6m signals: {cov_mat:.1f}%")

        # Empirical 6M bucket analysis on ALL matured bullish signals with delivery data
        emp = bull_d.dropna(subset=["ret_6m"]).copy()
        dd_e = pd.to_numeric(emp["ret_6m_dd"], errors="coerce")
        ret_e = pd.to_numeric(emp["ret_6m"], errors="coerce")
        emp["pnl"] = np.where(dd_e.notna() & (dd_e <= -HORIZON_CONFIG["6M"]["sl_pct"]), -HORIZON_CONFIG["6M"]["sl_pct"], ret_e) - COST_PCT

        bucket_sections.append(("Deliv_EMA20 (%)", _bucket_stats(emp, "Deliv_EMA20", [0, 30, 45, 60, 101], ["<30%", "30-45%", "45-60%", ">=60%"])))
        bucket_sections.append(("Deliv_Spike (Today/20d)", _bucket_stats(emp, "Deliv_Spike", [0, 0.85, 1.15, 1.40, 20.0], ["<0.85x", "0.85-1.15x", "1.15-1.40x", ">=1.40x"])))
        bucket_sections.append(("Deliv_5_50 Trend (5d/50d)", _bucket_stats(emp, "Deliv_5_50", [0, 0.95, 1.05, 10.0], ["<0.95 falling", "0.95-1.05 flat", ">=1.05 rising"])))

        r_deliv = _run_oos_and_mtm(
            bull_d, sym_lookup, breadth_s, close_panel,
            feature_subset=None, apply_v141_gates=True,
            add_delivery_features=True, min_deliv_ema20=None,
        )
        deliv_coefs = r_deliv.get("deliv_coefs", {})
        results.append(("v1.4.5-deliv-ml", r_deliv))

        r_deliv_g = _run_oos_and_mtm(
            bull_d, sym_lookup, breadth_s, close_panel,
            feature_subset=None, apply_v141_gates=True,
            add_delivery_features=True, min_deliv_ema20=30.0,
        )
        results.append(("v1.4.5-deliv-ml+gate30", r_deliv_g))

    sector_coefs = {}
    if test_sector:
        conn_s = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            bull_s = _attach_historical_sector_features(conn_s, bull)
        finally:
            conn_s.close()

        cov_s = (bull_s.dropna(subset=["ret_6m"])["Sec_Verdict"] != "Unmapped").mean() * 100.0
        print(f"Sector PULSE_INDEX coverage on matured bullish ret_6m signals: {cov_s:.1f}%")

        emp_s = bull_s.dropna(subset=["ret_6m"]).copy()
        dd_s = pd.to_numeric(emp_s["ret_6m_dd"], errors="coerce")
        ret_s = pd.to_numeric(emp_s["ret_6m"], errors="coerce")
        emp_s["pnl"] = np.where(dd_s.notna() & (dd_s <= -HORIZON_CONFIG["6M"]["sl_pct"]), -HORIZON_CONFIG["6M"]["sl_pct"], ret_s) - COST_PCT

        v_rows = []
        for lbl in ("Lean In", "Neutral", "Avoid", "Unmapped"):
            g = emp_s[emp_s["Sec_Verdict"] == lbl]["pnl"].values
            if len(g) == 0:
                continue
            w, l = g[g > 0], g[g <= 0]
            pf = round(float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 2.0, 2)
            v_rows.append({"bucket": lbl, "n": len(g), "win_pct": round(float(np.mean(g > 0) * 100.0), 1), "exp_pct": round(float(np.mean(g)), 2), "pf": pf})
        bucket_sections.append(("Sector Verdict (PULSE_INDEX)", v_rows))
        bucket_sections.append(("Sec_RS_3M vs Nifty 500 (%)", _bucket_stats(emp_s, "Sec_RS_3M", [-100, -5, 0, 5, 100], ["<-5%", "-5% to 0%", "0% to +5%", ">=+5%"])))
        bucket_sections.append(("Sec_Pct_Vs_EMA50 (%)", _bucket_stats(emp_s, "Sec_Pct_Vs_EMA50", [-100, 0, 100], ["Below 50 EMA", "Above 50 EMA"])))

        r_sec_ml = _run_oos_and_mtm(
            bull_s, sym_lookup, breadth_s, close_panel,
            feature_subset=None, apply_v141_gates=True,
            add_sector_features=True, exclude_avoid_sector=False,
        )
        sector_coefs = r_sec_ml.get("sector_coefs", {})
        results.append(("v1.4.6-sector-ml", r_sec_ml))

        r_sec_ml_na = _run_oos_and_mtm(
            bull_s, sym_lookup, breadth_s, close_panel,
            feature_subset=None, apply_v141_gates=True,
            add_sector_features=True, exclude_avoid_sector=True,
        )
        results.append(("v1.4.6-sector-ml+no-avoid", r_sec_ml_na))

        r_sec_gate = _run_oos_and_mtm(
            bull_s, sym_lookup, breadth_s, close_panel,
            feature_subset=None, apply_v141_gates=True,
            add_sector_features=False, exclude_avoid_sector=True,
        )
        results.append(("v1.4.6-no-avoid-gate", r_sec_gate))

    if test_sector_weights:
        conn_sw = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            bull_sw = _attach_historical_sector_features(conn_sw, bull)
        finally:
            conn_sw.close()

        cov_sw = (bull_sw.dropna(subset=["ret_6m"])["Sec_Verdict"] != "Unmapped").mean() * 100.0
        print(f"Sector PULSE_INDEX coverage on matured bullish ret_6m signals: {cov_sw:.1f}%")

        # Replace single baseline label cleanly for readability in sweep table
        if results and results[-1][0] == run_label:
            results[-1] = ("v1.4.1-current", results[-1][1])

        sweep_variants = [
            ("sec-weight-light (+3/0/-3)", {"lean_in": 0.03, "avoid": -0.03}),
            ("sec-weight-med (+5/0/-5)", {"lean_in": 0.05, "avoid": -0.05}),
            ("sec-weight-asym (+4+2/0/-6)", {"lean_in": 0.04, "sweet_spot": 0.02, "avoid": -0.06}),
            ("sec-avoid-pen-only (0/0/-8)", {"lean_in": 0.0, "avoid": -0.08}),
        ]
        for v_name, nudge_cfg in sweep_variants:
            rv = _run_oos_and_mtm(
                bull_sw, sym_lookup, breadth_s, close_panel,
                feature_subset=None, apply_v141_gates=True,
                sector_nudge=nudge_cfg,
            )
            results.append((v_name, rv))

    md_path = OUT_DIR / f"backtest_{run_label}_{today}.md"
    lines = [
        f"# Backtest Benchmark — {run_label} ({today})",
        f"- Git Tag/Ref: `{tag}` (`{commit}`)",
        "",
        "## Model Comparison (6M Top-20% OOS & MTM Portfolio Simulation)",
        "| Version | OOS Top20 n | OOS Win % | OOS Net Exp % | OOS PF | 4Y Ret % | 4Y CAGR % | 4Y MaxDD % | 2Y (2025-26) Ret % | 2Y CAGR % | 2Y PF | 2Y MaxDD % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    csv_path = OUT_DIR / "history.csv"
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        if write_header:
            writer.writerow([
                "Date", "Label", "Git_Tag", "Commit",
                "OOS_Top20_n", "OOS_WR_Pct", "OOS_Exp_Pct", "OOS_PF",
                "MTM_4Y_Ret_Pct", "MTM_4Y_CAGR_Pct", "MTM_4Y_MaxDD_Pct",
                "MTM_2Y_Ret_Pct", "MTM_2Y_CAGR_Pct", "MTM_2Y_PF", "MTM_2Y_MaxDD_Pct",
            ])
        for ver, res in results:
            m4, m2 = res["mtm_4y"], res["mtm_2y"]
            lines.append(
                f"| {ver} | {res['oos_top20_n']} | {res['oos_wr']}% | {res['oos_exp']:+.2f}% | {res['oos_pf']} | "
                f"{m4['tot_ret']:+.1f}% | {m4['cagr']:+.1f}% | {m4['max_dd']:.1f}% | "
                f"{m2['tot_ret']:+.1f}% | {m2['cagr']:+.1f}% | {m2['pf']} | {m2['max_dd']:.1f}% |"
            )
            writer.writerow([
                today, ver, tag, commit,
                res["oos_top20_n"], res["oos_wr"], res["oos_exp"], res["oos_pf"],
                m4["tot_ret"], m4["cagr"], m4["max_dd"],
                m2["tot_ret"], m2["cagr"], m2["pf"], m2["max_dd"],
            ])

    if bucket_sections:
        sec_title = "Empirical 6M Sector RS Buckets" if test_sector and not test_delivery else "Empirical 6M Delivery % Buckets"
        lines += ["", f"## {sec_title} (Matured Bullish Signals, Net of 0.40% Cost)"]
        for title, rows in bucket_sections:
            lines += [f"", f"### {title}", "| Bucket | n | Win % | Net Exp % | PF |", "|---|---:|---:|---:|---:|"]
            for b in rows:
                lines.append(f"| {b['bucket']} | {b['n']} | {b['win_pct']}% | {b['exp_pct']:+.2f}% | {b['pf']} |")

    if deliv_coefs:
        lines += ["", "## Learned Logistic Coefficients (Standardized Delivery Features)", "| Feature | Weight |", "|---|---:|"]
        for k, v in deliv_coefs.items():
            lines.append(f"| `{k}` | {v:+.4f} |")

    if sector_coefs:
        lines += ["", "## Learned Logistic Coefficients (Standardized Sector RS Features)", "| Feature | Weight |", "|---|---:|"]
        for k, v in sector_coefs.items():
            lines.append(f"| `{k}` | {v:+.4f} |")

    if not audit_df.empty:
        lines += ["", "## Production DB Walk-Forward Audit (`MODEL_PERFORMANCE_LOG`)", "| Horizon | Tier | OOS n | Win % | Net Exp % | PF |", "|---|---|---:|---:|---:|---:|"]
        for _, r in audit_df.iterrows():
            lines.append(f"| {r['Horizon']} | {r['Tier']} | {r['OOS_Signals']} | {r['Win_Rate_Pct']}% | {r['Net_Expectancy_Pct']:+.2f}% | {r['Profit_Factor']} |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved benchmark report: {md_path}")
    print("\n".join(lines))
    return md_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="v1.4.1", help="Version label for report filename")
    parser.add_argument("--no-compare-v140", action="store_true", help="Skip v1.4.0 baseline comparison")
    parser.add_argument("--test-delivery", action="store_true", help="Include 2022-2026 NSE delivery EMA experiment")
    parser.add_argument("--test-sector", action="store_true", help="Include 2022-2026 Sector RS experiment")
    parser.add_argument("--test-sector-weights", action="store_true", help="Sweep bounded Sector score nudges (ML weights untouched)")
    args = parser.parse_args()
    run_benchmark(
        label=args.label,
        compare_v140=not args.no_compare_v140,
        test_delivery=args.test_delivery,
        test_sector=args.test_sector,
        test_sector_weights=args.test_sector_weights,
    )
