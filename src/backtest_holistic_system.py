"""Holistic end-to-end backtest audit combining:
  - recommendation_engine.py scoring (v1.4.7 25-feature WF + sec-weight-asym) & stretch gates
  - portfolio.js execution rules (Market Mood cash throttle, Early Warning -6% trim,
    sector concentration cap, winner drift trim, T1 partial book + BE SL, pyramiding)
  - Dynamic equity-% sizing (scales seamlessly from ₹50L to ₹1Cr+)
  - Nifty 500 benchmark comparison (year-by-year & full period)
  - Weight distribution & Win-Big / Lose-Small asymmetry diagnostics

Saves full report to tests/backtests/holistic_system_audit_2026-12-21.md.
"""

from __future__ import annotations

import datetime
import sqlite3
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
from run_backtest_benchmark import (
    DB_PATH,
    OUT_DIR,
    _attach_historical_sector_features,
    _load_daily_close_panel,
)


def _prepare_holistic_data():
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        sr_df = pd.read_sql_query("SELECT * FROM SIGNAL_RETURNS WHERE Signal_date >= '2022-01-01'", conn)
        sr_df["Signal_date_dt"] = pd.to_datetime(sr_df["Signal_date"], errors="coerce")
        sr_df["Symbol"] = sr_df["Symbol"].astype(str).str.upper().str.strip()
        acc_f, ema_f = _load_leak_free_signal_features(conn)
        sym_lookup = _build_symbol_history_lookup(sr_df)
        bull = sr_df[sr_df["Signal_Type"].isin(BULLISH_TYPES)].copy()
        bull["Signal_date_str"] = bull["Signal_date_dt"].dt.strftime("%Y-%m-%d")
        if not acc_f.empty:
            bull = bull.merge(acc_f, left_on=["Symbol", "Signal_date_str"], right_on=["Symbol", "Signal_date"], how="left", suffixes=("", "_acc"))
        if not ema_f.empty:
            bull = bull.merge(ema_f, left_on=["Symbol", "Signal_date_str"], right_on=["Symbol", "Signal_date"], how="left", suffixes=("", "_ema"))
        bull = _attach_historical_sector_features(conn, bull)

        n500 = pd.read_sql_query(
            """
            SELECT DATE(Date) AS DateStr, Close
            FROM MARKET_INDEX_HISTORY
            WHERE Index_Name = 'Nifty 500' AND Close IS NOT NULL
            ORDER BY DateStr ASC
            """,
            conn,
        )
    finally:
        conn.close()

    n500["Date"] = pd.to_datetime(n500["DateStr"], errors="coerce")
    n500["Close"] = pd.to_numeric(n500["Close"], errors="coerce")
    n500 = n500.dropna(subset=["Date", "Close"]).drop_duplicates("Date").sort_values("Date")

    breadth_s = _compute_breadth_series_for_df(bull)
    close_panel = _load_daily_close_panel()

    # Build strictly causal EMA20 panel
    ema20_panel: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sym, (dts, cls) in close_panel.items():
        if len(cls) == 0:
            continue
        e20 = pd.Series(cls, dtype=float).ewm(span=20, adjust=False).mean().values
        ema20_panel[sym] = (dts, cls, e20)

    # Causal daily Market Mood lookup from breadth_wr_1m
    b_df = pd.DataFrame({
        "dt": bull["Signal_date_dt"].dt.normalize().values,
        "bwr": breadth_s.values,
    }).dropna().groupby("dt")["bwr"].last().sort_index()
    mood_dts = b_df.index.values.astype("datetime64[D]")
    mood_vals = b_df.values

    def get_mood(d_ts: pd.Timestamp) -> str:
        d64 = np.datetime64(d_ts.date(), "D")
        pos = np.searchsorted(mood_dts, d64, side="right") - 1
        if pos < 0:
            return "NEUTRAL"
        wr = float(mood_vals[pos])
        if wr >= 0.45:
            return "HOT"
        if wr < 0.35:
            return "COLD"
        return "NEUTRAL"

    cfg = HORIZON_CONFIG["6M"]
    sub = bull.dropna(subset=["ret_6m"]).sort_values("Signal_date_dt").copy()
    dd = pd.to_numeric(sub["ret_6m_dd"], errors="coerce")
    ret = pd.to_numeric(sub["ret_6m"], errors="coerce")
    pnls = np.where(dd.notna() & (dd <= -cfg["sl_pct"]), -cfg["sl_pct"], ret) - COST_PCT
    y = (pnls > 0).astype(float)

    X_all = _extract_feature_matrix(sub, sym_lookup, breadth_s.loc[sub.index], "6M")
    max_dt = sub["Signal_date_dt"].max()
    age_days = np.maximum(0.0, (max_dt - sub["Signal_date_dt"]).dt.days.values.astype(float))
    weights = np.power(0.5, age_days / HALF_LIFE_DAYS)

    split_idx = int(len(sub) * 0.60)
    wf_model = fit_logistic_model(X_all.iloc[:split_idx], y[:split_idx], weights[:split_idx], l2_reg=3.0)
    oos_probs = predict_proba_model(wf_model, X_all.iloc[split_idx:])
    full_probs = predict_proba_model(wf_model, X_all)

    # Apply v1.4.7 sec-weight-asym nudge (+0.04 Lean In, +0.02 sweet spot 0..5% 3M RS, -0.06 Avoid)
    def _nudge(df_part: pd.DataFrame) -> np.ndarray:
        v = df_part["Sec_Verdict"].values
        rs3 = pd.to_numeric(df_part.get("Sec_RS_3M", np.nan), errors="coerce").values
        n = np.zeros(len(df_part), dtype=float)
        lean = v == "Lean In"
        n[lean] += 0.04
        n[lean & np.isfinite(rs3) & (rs3 >= 0.0) & (rs3 <= 5.0)] += 0.02
        n[v == "Avoid"] -= 0.06
        return n

    full_probs = np.clip(full_probs + _nudge(sub), 0.01, 0.99)
    oos_probs = np.clip(oos_probs + _nudge(sub.iloc[split_idx:]), 0.01, 0.99)
    p_cut = float(np.quantile(oos_probs, 0.80))
    p_strong = float(np.quantile(oos_probs, 0.95))

    # Attach causal pct_vs_ema20
    pct_e20_arr = np.full(len(sub), np.nan, dtype=float)
    syms = sub["Symbol"].values
    dts_sig = sub["Signal_date_dt"].values
    for i in range(len(sub)):
        sym = syms[i]
        if sym not in ema20_panel:
            continue
        dts, cls, e20 = ema20_panel[sym]
        pos = np.searchsorted(dts, np.datetime64(dts_sig[i]), side="right") - 1
        if pos < 0:
            continue
        ev, cv = e20[pos], cls[pos]
        if np.isfinite(ev) and ev > 0 and np.isfinite(cv):
            pct_e20_arr[i] = (cv / ev - 1.0) * 100.0

    sub["prob"] = full_probs
    sub["pct_vs_ema20"] = pct_e20_arr
    mom2_col = "Mom2" if "Mom2" in sub.columns else None
    sub["mom2_val"] = pd.to_numeric(sub[mom2_col], errors="coerce") if mom2_col else np.nan
    sub["sec_key"] = sub["PULSE_INDEX"].fillna("Unmapped").astype(str) if "PULSE_INDEX" in sub.columns else "Unmapped"

    stage2 = pd.to_numeric(sub["Stage2_Trend"], errors="coerce").fillna(0) == 1 if "Stage2_Trend" in sub.columns else True
    p52 = pd.to_numeric(sub["Pct_From_52WH"], errors="coerce").fillna(-99) if "Pct_From_52WH" in sub.columns else pd.Series(0.0, index=sub.index)
    pct_e20_s = sub["pct_vs_ema20"]

    sub["eligible"] = stage2 & (p52 >= -25.0)
    sub["is_strong"] = sub["prob"] >= p_strong
    sub["is_lean_in"] = sub["Sec_Verdict"] == "Lean In"
    sub["is_archetype"] = (
        stage2
        & (p52 >= -15.0)
        & pct_e20_s.between(-2.0, 6.0, inclusive="both").fillna(False)
    )

    cand = sub[sub["eligible"] & (sub["prob"] >= p_cut)].copy()
    cand["dt_norm"] = cand["Signal_date_dt"].dt.normalize()
    cand = cand.sort_values(["dt_norm", "prob"], ascending=[True, False])

    print(
        f"Data ready: {len(cand)} top-20% Stage-2 signals | "
        f"EMA20 cov={cand['pct_vs_ema20'].notna().mean()*100:.1f}% | "
        f"Mom2 cov={cand['mom2_val'].notna().mean()*100:.1f}% | "
        f"Nifty 500={n500['Date'].min().date()}..{n500['Date'].max().date()} | "
        f"Mood sample (last): {get_mood(max_dt)}"
    )
    return cand, close_panel, get_mood, n500, max_dt, p_cut, p_strong


def _lookup_px(close_panel: dict, sym: str, c64: np.datetime64) -> float | None:
    if sym not in close_panel:
        return None
    dts, cls = close_panel[sym]
    idx = np.searchsorted(dts, c64, side="right") - 1
    if idx < 0:
        return None
    px = float(cls[idx])
    return px if px > 10.0 else None


def sim_holistic(cand_all: pd.DataFrame, close_panel: dict, get_mood, max_dt: pd.Timestamp, start_date: str, cfg: dict) -> dict:
    cand = cand_all[cand_all["Signal_date_dt"] >= pd.Timestamp(start_date)]

    ema20_max = cfg.get("ema20_max")
    ema20_min = cfg.get("ema20_min")
    mom2_max = cfg.get("mom2_max")
    if ema20_max is not None:
        cand = cand[cand["pct_vs_ema20"].isna() | (cand["pct_vs_ema20"] <= ema20_max)]
    if ema20_min is not None:
        cand = cand[cand["pct_vs_ema20"].isna() | (cand["pct_vs_ema20"] >= ema20_min)]
    if mom2_max is not None:
        cand = cand[cand["mom2_val"].isna() | (cand["mom2_val"] <= mom2_max)]

    if cand.empty:
        return {"tot_ret": 0.0, "cagr": 0.0, "max_dd": 0.0, "calmar": 0.0, "pf": 0.0, "win_rate": 0.0, "trades": 0}

    capital = 5_000_000.0
    cash = capital
    positions: dict[str, dict] = {}

    closed_pnls: list[float] = []
    closed_eq_pcts: list[float] = []
    hold_days_list: list[int] = []
    total_entries = 0
    total_exits = 0

    eq_curve: list[float] = []
    eq_dates: list[pd.Timestamp] = []
    dep_curve: list[float] = []
    pos_counts: list[int] = []
    all_wts: list[float] = []
    core_gt5_counts: list[int] = []
    max_gt8 = 0
    max_sec_wt = 0.0

    cand_by_dt = {}
    for dt, g in cand.groupby("dt_norm"):
        cand_by_dt[dt] = list(zip(
            g["Symbol"].values,
            g["is_strong"].values,
            g["is_archetype"].values,
            g["is_lean_in"].values,
            g["sec_key"].values,
        ))

    min_d = cand["dt_norm"].min()
    cal_days = pd.date_range(min_d, max_dt.normalize(), freq="B")

    sizing_mode = cfg.get("sizing_mode", "tiered_fixed")
    fixed_rs = float(cfg.get("fixed_rs", 50_000.0))
    base_pct = float(cfg.get("base_pct", 3.0))
    strong_pct = float(cfg.get("strong_pct", 5.0))
    max_positions = int(cfg.get("max_positions", 22))
    max_weight_pct = float(cfg.get("max_weight_pct", 8.0))
    core_threshold_pct = float(cfg.get("core_threshold_pct", 5.0))
    max_core_winners = cfg.get("max_core_winners", 4)
    pyramids = int(cfg.get("pyramids", 2))
    pyr1_trig = float(cfg.get("pyr1_trig", 6.0))
    pyr2_trig = float(cfg.get("pyr2_trig", 14.0))
    pyr_add_pct = float(cfg.get("pyr_add_pct", 2.5))
    mood_caps = cfg.get("mood_caps", (100.0, 100.0, 100.0))  # (HOT, NEUTRAL, COLD)
    early_warn_pct = cfg.get("early_warn_pct")  # e.g. -6.0 trims 50%
    sector_cap_pct = cfg.get("sector_cap_pct")  # e.g. 25.0 or 30.0
    drift_trim_above = cfg.get("drift_trim_above")  # e.g. 10.0 or 12.0
    drift_trim_to = cfg.get("drift_trim_to", 8.0)
    sl_pct = float(cfg.get("sl_pct", 12.0))
    t1_pct = cfg.get("t1_pct", 35.0)
    t1_book_pct = float(cfg.get("t1_book_pct", 40.0))
    trail_pct = float(cfg.get("trail_pct", 15.0))
    hard_max_days = cfg.get("hard_max_days", 180)
    smart_180_min_gain = cfg.get("smart_180_min_gain")

    for cur_d in cal_days:
        c64 = np.datetime64(cur_d)
        mood = get_mood(cur_d)
        mood_cap_pct = mood_caps[0] if mood == "HOT" else (mood_caps[2] if mood == "COLD" else mood_caps[1])

        # Compute pre-trade equity for consistent % math
        for sym, pos in positions.items():
            px = _lookup_px(close_panel, sym, c64)
            if px is not None:
                pos["cur"] = px
                pos["peak"] = max(pos["peak"], px)
        pre_eq = cash + sum(p["qty"] * p["cur"] for p in positions.values())

        # 1. Exits, T1 Partial Booking, Early Warning & Drift Trim
        to_close = []
        for sym, pos in positions.items():
            px = pos["cur"]
            avg = pos["avg"]
            held_days = (cur_d - pos["dt"]).days
            gain_pct = (px / avg - 1.0) * 100.0

            # Partial T1 profit book + move SL to breakeven
            if t1_book_pct > 0 and t1_pct is not None and not pos["t1_done"] and px >= avg * (1.0 + t1_pct / 100.0):
                sell_qty = int(pos["qty"] * (t1_book_pct / 100.0))
                if 0 < sell_qty < pos["qty"]:
                    gross = sell_qty * px
                    cash += gross * (1.0 - COST_PCT / 100.0)
                    pos["qty"] -= sell_qty
                    pos["t1_done"] = True
                    pos["be_active"] = True
                    total_exits += 1
                    pnl_pct = gain_pct - COST_PCT
                    closed_pnls.append(pnl_pct)
                    closed_eq_pcts.append((gross * pnl_pct / 100.0) / pre_eq * 100.0)
                    hold_days_list.append(held_days)

            # Stop calculation
            floor_px = avg if pos["be_active"] else avg * (1.0 - sl_pct / 100.0)
            stop_px = max(floor_px, pos["peak"] * (1.0 - trail_pct / 100.0))

            hit_stop = px <= stop_px
            if hard_max_days is not None and held_days >= hard_max_days:
                hit_max = not (smart_180_min_gain is not None and gain_pct >= smart_180_min_gain)
            else:
                hit_max = False

            if hit_stop or hit_max:
                to_close.append((sym, px, held_days))
                continue

            # Early Warning trim 50% (once) — mirrors portfolio.js
            if early_warn_pct is not None and not pos["ew_done"] and gain_pct <= early_warn_pct and pos["qty"] >= 2:
                trim_qty = int(pos["qty"] * 0.5)
                if 0 < trim_qty < pos["qty"]:
                    gross = trim_qty * px
                    cash += gross * (1.0 - COST_PCT / 100.0)
                    pos["qty"] -= trim_qty
                    pos["ew_done"] = True
                    total_exits += 1
                    pnl_pct = gain_pct - COST_PCT
                    closed_pnls.append(pnl_pct)
                    closed_eq_pcts.append((gross * pnl_pct / 100.0) / pre_eq * 100.0)
                    hold_days_list.append(held_days)

            # Winner drift trim (optional)
            if drift_trim_above is not None and pre_eq > 0:
                wt_pct = (pos["qty"] * px) / pre_eq * 100.0
                if wt_pct > drift_trim_above:
                    excess_rs = (pos["qty"] * px) - pre_eq * (drift_trim_to / 100.0)
                    trim_qty = int(excess_rs / px)
                    if 0 < trim_qty < pos["qty"]:
                        gross = trim_qty * px
                        cash += gross * (1.0 - COST_PCT / 100.0)
                        pos["qty"] -= trim_qty
                        total_exits += 1
                        pnl_pct = gain_pct - COST_PCT
                        closed_pnls.append(pnl_pct)
                        closed_eq_pcts.append((gross * pnl_pct / 100.0) / pre_eq * 100.0)
                        hold_days_list.append(held_days)

        for sym, px, held_days in to_close:
            pos = positions.pop(sym)
            gross = pos["qty"] * px
            cash += gross * (1.0 - COST_PCT / 100.0)
            total_exits += 1
            pnl_pct = ((px / pos["avg"]) - 1.0) * 100.0 - COST_PCT
            closed_pnls.append(pnl_pct)
            closed_eq_pcts.append((pos["qty"] * pos["avg"] * pnl_pct / 100.0) / pre_eq * 100.0)
            hold_days_list.append(held_days)

        # Recompute live equity & sector exposures
        pos_val = sum(p["qty"] * p["cur"] for p in positions.values())
        equity = cash + pos_val
        max_deploy_rs = equity * (mood_cap_pct / 100.0)
        deploy_room = max(0.0, max_deploy_rs - pos_val)
        max_stock_rs = equity * (max_weight_pct / 100.0)
        core_rs = equity * (core_threshold_pct / 100.0)

        sec_vals: dict[str, float] = {}
        for p in positions.values():
            sk = p["sec"]
            sec_vals[sk] = sec_vals.get(sk, 0.0) + p["qty"] * p["cur"]

        # 2. Pyramiding on winners (respects Mood cash cap, 8% cap, Core<=4, Sector cap)
        if pyramids > 0 and deploy_room >= equity * 0.005:
            for sym, pos in positions.items():
                if pos["adds"] >= pyramids or deploy_room < equity * 0.005:
                    continue
                px = pos["cur"]
                avg = pos["avg"]
                gain_pct = (px / avg - 1.0) * 100.0
                if gain_pct <= 0:
                    continue
                trig = (pos["adds"] == 0 and gain_pct >= pyr1_trig) or (pos["adds"] == 1 and gain_pct >= pyr2_trig)
                if not trig:
                    continue
                cur_val = pos["qty"] * px
                headroom = max_stock_rs - cur_val
                if headroom < equity * 0.005:
                    continue

                if sector_cap_pct is not None and pos["sec"] != "Unmapped":
                    sec_room = equity * (sector_cap_pct / 100.0) - sec_vals.get(pos["sec"], 0.0)
                    headroom = min(headroom, sec_room)
                    if headroom < equity * 0.005:
                        continue

                desired_add = fixed_rs if sizing_mode == "fixed_rs" else equity * (pyr_add_pct / 100.0)
                alloc = min(desired_add, headroom, deploy_room, cash * 0.98)

                if max_core_winners is not None and (cur_val + alloc) > core_rs:
                    other_cores = sum(1 for s2, p2 in positions.items() if s2 != sym and (p2["qty"] * p2["cur"] > core_rs))
                    if other_cores >= max_core_winners:
                        continue

                qty_add = int(alloc / px)
                if qty_add <= 0:
                    continue
                cost = qty_add * px
                total_cost = pos["avg"] * pos["qty"] + cost
                pos["qty"] += qty_add
                pos["avg"] = total_cost / pos["qty"]
                pos["adds"] += 1
                cash -= cost
                deploy_room -= cost
                sec_vals[pos["sec"]] = sec_vals.get(pos["sec"], 0.0) + cost
                total_entries += 1

        # 3. Enter new positions
        if cur_d in cand_by_dt and len(positions) < max_positions and deploy_room >= equity * 0.005:
            for sym, is_strong, is_arch, is_lean, sec_key in cand_by_dt[cur_d]:
                if len(positions) >= max_positions or sym in positions or deploy_room < equity * 0.005:
                    continue
                px = _lookup_px(close_panel, sym, c64)
                if px is None:
                    continue
                boost = bool(is_strong or (is_arch and is_lean))
                if sizing_mode == "fixed_rs":
                    target_alloc = fixed_rs
                else:
                    target_alloc = equity * ((strong_pct if boost else base_pct) / 100.0)

                headroom = max_stock_rs
                if sector_cap_pct is not None and sec_key != "Unmapped":
                    sec_room = equity * (sector_cap_pct / 100.0) - sec_vals.get(sec_key, 0.0)
                    headroom = min(headroom, sec_room)
                alloc = min(target_alloc, headroom, deploy_room, cash * 0.98)
                if alloc < equity * 0.005:
                    continue
                qty = int(alloc / px)
                if qty <= 0:
                    continue
                cost = qty * px
                cash -= cost
                deploy_room -= cost
                sec_vals[sec_key] = sec_vals.get(sec_key, 0.0) + cost
                total_entries += 1
                positions[sym] = {
                    "qty": qty,
                    "avg": px,
                    "cur": px,
                    "peak": px,
                    "dt": cur_d,
                    "sec": sec_key,
                    "adds": 0,
                    "t1_done": False,
                    "be_active": False,
                    "ew_done": False,
                }

        pos_val = sum(p["qty"] * p["cur"] for p in positions.values())
        mtm = cash + pos_val
        eq_curve.append(mtm)
        eq_dates.append(cur_d)
        dep_curve.append((pos_val / mtm * 100.0) if mtm > 0 else 0.0)
        pos_counts.append(len(positions))
        if mtm > 0 and positions:
            wts = [p["qty"] * p["cur"] / mtm * 100.0 for p in positions.values()]
            all_wts.extend(wts)
            core_gt5_counts.append(sum(1 for w in wts if w > 5.0))
            gt8 = sum(1 for w in wts if w > 8.0)
            if gt8 > max_gt8:
                max_gt8 = gt8
            sv_cur = {}
            for p in positions.values():
                sk = p["sec"]
                if sk != "Unmapped":
                    sv_cur[sk] = sv_cur.get(sk, 0.0) + p["qty"] * p["cur"] / mtm * 100.0
            if sv_cur:
                ms = max(sv_cur.values())
                if ms > max_sec_wt:
                    max_sec_wt = ms

    eq = np.array(eq_curve, dtype=float)
    peaks = np.maximum.accumulate(eq)
    dds = (eq / peaks - 1.0) * 100.0
    max_dd = float(np.min(dds))
    years = max(0.25, (cal_days[-1] - cal_days[0]).days / 365.25)
    months = years * 12.0
    tot_ret = (eq[-1] / capital - 1.0) * 100.0
    cagr = ((eq[-1] / capital) ** (1.0 / years) - 1.0) * 100.0
    cp = np.array(closed_pnls, dtype=float) if closed_pnls else np.array([0.0])
    ce = np.array(closed_eq_pcts, dtype=float) if closed_eq_pcts else np.array([0.0])
    cw, cl = cp[cp > 0], cp[cp <= 0]
    ew_arr, el_arr = ce[ce > 0], ce[ce <= 0]
    pf = float(cw.sum() / abs(cl.sum())) if len(cl) and cl.sum() != 0 else 2.0
    calmar = cagr / abs(max_dd) if max_dd < -0.1 else 0.0
    avg_win = float(cw.mean()) if len(cw) else 0.0
    avg_loss = float(cl.mean()) if len(cl) else 0.0
    avg_win_eq = float(ew_arr.mean()) if len(ew_arr) else 0.0
    avg_loss_eq = float(el_arr.mean()) if len(el_arr) else 0.0
    payoff = abs(avg_win / avg_loss) if avg_loss != 0 else 0.0
    rs_payoff = abs(avg_win_eq / avg_loss_eq) if avg_loss_eq != 0 else 0.0

    # Yearly returns
    eq_s = pd.Series(eq, index=pd.DatetimeIndex(eq_dates))
    yearly = {}
    for yr in sorted(eq_s.index.year.unique()):
        ys = eq_s[eq_s.index.year == yr]
        prev_ys = eq_s[eq_s.index.year == yr - 1]
        base_v = float(prev_ys.iloc[-1]) if not prev_ys.empty else capital
        yearly[int(yr)] = round((float(ys.iloc[-1]) / base_v - 1.0) * 100.0, 1)

    wt_arr = np.array(all_wts, dtype=float) if all_wts else np.array([0.0])
    return {
        "tot_ret": round(tot_ret, 1),
        "cagr": round(cagr, 1),
        "max_dd": round(max_dd, 1),
        "calmar": round(calmar, 2),
        "pf": round(pf, 2),
        "win_rate": round(float(np.mean(cp > 0) * 100.0), 1) if closed_pnls else 0.0,
        "trades": len(closed_pnls),
        "avg_dep": round(float(np.mean(dep_curve)), 1),
        "avg_pos": round(float(np.mean(pos_counts)), 1),
        "trades_mo": round((total_entries + total_exits) / months, 1),
        "avg_hold_d": round(float(np.mean(hold_days_list)), 0) if hold_days_list else 0.0,
        "avg_win": round(avg_win, 1),
        "avg_loss": round(avg_loss, 1),
        "payoff": round(payoff, 2),
        "avg_win_eq": round(avg_win_eq, 2),
        "avg_loss_eq": round(avg_loss_eq, 2),
        "rs_payoff": round(rs_payoff, 2),
        "med_wt": round(float(np.median(wt_arr)), 1),
        "p75_wt": round(float(np.quantile(wt_arr, 0.75)), 1),
        "p90_wt": round(float(np.quantile(wt_arr, 0.90)), 1),
        "max_wt": round(float(np.max(wt_arr)), 1),
        "avg_core_gt5": round(float(np.mean(core_gt5_counts)), 1) if core_gt5_counts else 0.0,
        "max_gt8": max_gt8,
        "max_sec_wt": round(max_sec_wt, 1),
        "yearly": yearly,
    }


def _nifty_yearly(n500: pd.DataFrame, years: list[int]) -> dict[int, float]:
    s = n500.set_index("Date")["Close"].sort_index()
    out = {}
    for yr in years:
        ys = s[s.index.year == yr]
        prev = s[s.index.year == yr - 1]
        if ys.empty:
            continue
        base_v = float(prev.iloc[-1]) if not prev.empty else float(ys.iloc[0])
        out[yr] = round((float(ys.iloc[-1]) / base_v - 1.0) * 100.0, 1)
    return out


def _run_table(title: str, variants: list[tuple[str, dict]], cand, close_panel, get_mood, max_dt) -> tuple[str, list[dict]]:
    rows = []
    lines = [
        f"## {title}",
        "",
        "| Variant | 4Y Ret | 4Y CAGR | MaxDD | Calmar | Avg Pos | Dep | Tr/Mo | 4Y PF | WR | Win/Loss% | MaxSec% | 2Y Ret | 2Y MaxDD | 2Y PF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, cfg in variants:
        r4 = sim_holistic(cand, close_panel, get_mood, max_dt, "2022-01-01", cfg)
        r2 = sim_holistic(cand, close_panel, get_mood, max_dt, "2025-01-01", cfg)
        rows.append({"name": name, "cfg": cfg, "r4": r4, "r2": r2})
        lines.append(
            f"| {name} | {r4['tot_ret']:+.1f}% | {r4['cagr']:.1f}% | {r4['max_dd']:.1f}% | {r4['calmar']:.2f} | "
            f"{r4['avg_pos']:.1f} | {r4['avg_dep']:.0f}% | {r4['trades_mo']:.1f} | {r4['pf']:.2f} | {r4['win_rate']:.0f}% | "
            f"{r4['payoff']:.2f}x | {r4['max_sec_wt']:.0f}% | {r2['tot_ret']:+.1f}% | {r2['max_dd']:.1f}% | {r2['pf']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines), rows


def main():
    cand, close_panel, get_mood, n500, max_dt, p_cut, p_strong = _prepare_holistic_data()

    # Tuned dynamic base from v2 sweep
    base = dict(
        sizing_mode="tiered_fixed",
        base_pct=3.0,
        strong_pct=5.0,
        max_positions=18,
        max_weight_pct=8.0,
        core_threshold_pct=5.0,
        max_core_winners=4,
        pyramids=2,
        pyr1_trig=6.0,
        pyr2_trig=14.0,
        pyr_add_pct=2.5,
        mood_caps=(100.0, 100.0, 100.0),
        ema20_max=None,
        mom2_max=None,
        early_warn_pct=None,
        sector_cap_pct=None,
        drift_trim_above=None,
        sl_pct=12.0,
        t1_pct=35.0,
        t1_book_pct=40.0,
        trail_pct=15.0,
        hard_max_days=180,
    )

    def _m(**kw):
        d = dict(base)
        d.update(kw)
        return d

    # Part 1: Current Live System vs Tuned Holistic Base
    p1_vars = [
        ("Current Live (₹50K, 90/65/40, >6%chk, EW-6%, SL15)", dict(
            sizing_mode="fixed_rs", fixed_rs=50_000.0, max_positions=25, max_weight_pct=12.0,
            core_threshold_pct=5.0, max_core_winners=None, pyramids=2, pyr1_trig=6.0, pyr2_trig=14.0,
            mood_caps=(90.0, 65.0, 40.0), ema20_max=6.0, mom2_max=20.0,
            early_warn_pct=-6.0, sector_cap_pct=None, drift_trim_above=15.0, drift_trim_to=15.0,
            sl_pct=15.0, t1_pct=35.0, t1_book_pct=40.0, trail_pct=15.0, hard_max_days=180,
        )),
        ("Tuned Base (3%/5%, Core<=4, 8% cap, SL12/T1+35b40)", base),
        ("Tuned Base + No T1 Partial (pure Trail15/180d)", _m(t1_book_pct=0.0)),
    ]
    md1, r1 = _run_table("Part 1 — Current Live System vs Tuned Holistic Base", p1_vars, cand, close_panel, get_mood, max_dt)

    # Part 2: Engine Stretch / Entry Gate Ablation (on Tuned Base)
    p2_vars = [
        ("Off (no EMA20 / Mom2 gate)", _m(ema20_max=None, mom2_max=None)),
        ("Current Engine (EMA20<=6% & Mom2<=20%)", _m(ema20_max=6.0, mom2_max=20.0)),
        ("Relaxed (EMA20<=8% & Mom2<=25%)", _m(ema20_max=8.0, mom2_max=25.0)),
        ("EMA20<=8% only", _m(ema20_max=8.0, mom2_max=None)),
        ("EMA20<=10% only", _m(ema20_max=10.0, mom2_max=None)),
    ]
    md2, r2_t = _run_table("Part 2 — Engine Stretch / Entry Gate Ablation", p2_vars, cand, close_panel, get_mood, max_dt)

    # Part 3: Market Mood Cash Throttle Ablation (on Tuned Base)
    p3_vars = [
        ("Off (100% / 100% / 100%)", _m(mood_caps=(100.0, 100.0, 100.0))),
        ("Current Live (90% / 65% / 40%)", _m(mood_caps=(90.0, 65.0, 40.0))),
        ("Moderate (95% / 75% / 50%)", _m(mood_caps=(95.0, 75.0, 50.0))),
        ("Mild (95% / 80% / 60%)", _m(mood_caps=(95.0, 80.0, 60.0))),
    ]
    md3, r3_t = _run_table("Part 3 — Market Mood Cash Throttle Ablation", p3_vars, cand, close_panel, get_mood, max_dt)

    # Part 4: Portfolio.js Risk Guardrails Ablation (on Tuned Base)
    p4_vars = [
        ("Base (no EW, no SecCap, no DriftTrim)", base),
        ("Early Warning -6% trim 50% ON", _m(early_warn_pct=-6.0)),
        ("Sector Cap <= 30%", _m(sector_cap_pct=30.0)),
        ("Sector Cap <= 25%", _m(sector_cap_pct=25.0)),
        ("Winner Drift Trim >10% -> 8%", _m(drift_trim_above=10.0, drift_trim_to=8.0)),
        ("Winner Drift Trim >12% -> 10%", _m(drift_trim_above=12.0, drift_trim_to=10.0)),
    ]
    md4, r4_t = _run_table("Part 4 — Portfolio.js Risk Guardrails Ablation", p4_vars, cand, close_panel, get_mood, max_dt)

    # Part 5: Combined Best Holistic Candidates across Max 18 / 22 / 25
    p5_vars = [
        ("Holistic A: Max18 · 3/5% · Core<=4 · Sec30% · MoodOff", _m(max_positions=18, sector_cap_pct=30.0, mood_caps=(100, 100, 100))),
        ("Holistic B: Max18 · 3/5% · Core<=4 · Sec30% · Mood95/80/60", _m(max_positions=18, sector_cap_pct=30.0, mood_caps=(95, 80, 60))),
        ("Holistic C: Max18 · 3/5% · Core<=4 · Sec25% · Drift>12→10", _m(max_positions=18, sector_cap_pct=25.0, drift_trim_above=12.0, drift_trim_to=10.0)),
        ("Holistic D: Max22 · 3/5% · Core<=4 · Sec30% · Mood95/80/60", _m(max_positions=22, sector_cap_pct=30.0, mood_caps=(95, 80, 60))),
        ("Holistic E: Max22 · 3/5% · Core<=4 · Sec25% · T1+35b40", _m(max_positions=22, sector_cap_pct=25.0)),
        ("Holistic F: Max25 · 3/5% · Core<=4 · Sec25% · T1+35b40", _m(max_positions=25, sector_cap_pct=25.0)),
        ("Holistic G: Max25 · 3/5% · Core<=4 · Sec25% · Mood95/75/50", _m(max_positions=25, sector_cap_pct=25.0, mood_caps=(95, 75, 50))),
    ]
    md5, r5_t = _run_table("Part 5 — Combined Best Holistic Candidates (Max 18 / 22 / 25)", p5_vars, cand, close_panel, get_mood, max_dt)

    # Pick holistic winner respecting MaxDD >= -15.5% (or best Calmar overall)
    ok5 = [x for x in r5_t if x["r4"]["max_dd"] >= -15.5 and x["r2"]["max_dd"] >= -13.0]
    pool5 = ok5 if ok5 else r5_t
    winner = max(pool5, key=lambda x: x["r4"]["cagr"] * 0.45 + x["r4"]["calmar"] * 7.0 + x["r2"]["pf"] * 3.5)
    cur_live = r1[0]

    # Part 6: Deep Diagnostics (Year-by-Year vs Nifty 500, Weight Dist, Win-Big / Lose-Small)
    years = sorted(winner["r4"]["yearly"].keys())
    n_yr = _nifty_yearly(n500, years)
    # Full period Nifty 500 return from 2022-01-01 to max_dt
    n_s = n500[(n500["Date"] >= "2022-01-01") & (n500["Date"] <= max_dt)].set_index("Date")["Close"]
    n_tot = (float(n_s.iloc[-1]) / float(n_s.iloc[0]) - 1.0) * 100.0
    n_yrs = max(0.25, (n_s.index[-1] - n_s.index[0]).days / 365.25)
    n_cagr = ((float(n_s.iloc[-1]) / float(n_s.iloc[0])) ** (1.0 / n_yrs) - 1.0) * 100.0

    w4 = winner["r4"]
    c4 = cur_live["r4"]
    md6_lines = [
        f"## Part 6 — Deep Diagnostics: `{winner['name']}` vs Current Live vs Nifty 500",
        "",
        "### Year-by-Year Return vs Nifty 500",
        "",
        "| Year | Current Live | Holistic Winner | Nifty 500 | Alpha vs N500 |",
        "|---|---:|---:|---:|---:|",
    ]
    for yr in years:
        cv = c4["yearly"].get(yr, 0.0)
        wv = w4["yearly"].get(yr, 0.0)
        nv = n_yr.get(yr, 0.0)
        md6_lines.append(f"| {yr} | {cv:+.1f}% | **{wv:+.1f}%** | {nv:+.1f}% | {wv - nv:+.1f}% |")
    md6_lines.append(f"| **Full 4Y Total** | {c4['tot_ret']:+.1f}% | **{w4['tot_ret']:+.1f}%** | {n_tot:+.1f}% | {w4['tot_ret'] - n_tot:+.1f}% |")
    md6_lines.append(f"| **4Y CAGR** | {c4['cagr']:.1f}% | **{w4['cagr']:.1f}%** | {n_cagr:.1f}% | {w4['cagr'] - n_cagr:+.1f}% |")
    md6_lines += [
        "",
        "### Win-Big / Lose-Small Asymmetry & Weight Distribution",
        "",
        "| Metric | Current Live | Holistic Winner |",
        "|---|---:|---:|",
        f"| Avg Winning Trade % | {c4['avg_win']:+.1f}% | **{w4['avg_win']:+.1f}%** |",
        f"| Avg Losing Trade % | {c4['avg_loss']:+.1f}% | **{w4['avg_loss']:+.1f}%** |",
        f"| Trade Payoff Ratio (Win/Loss %) | {c4['payoff']:.2f}x | **{w4['payoff']:.2f}x** |",
        f"| Avg Winner Impact on Equity | {c4['avg_win_eq']:+.2f}% | **{w4['avg_win_eq']:+.2f}%** |",
        f"| Avg Loser Impact on Equity | {c4['avg_loss_eq']:+.2f}% | **{w4['avg_loss_eq']:+.2f}%** |",
        f"| Equity-Weighted Payoff Ratio | {c4['rs_payoff']:.2f}x | **{w4['rs_payoff']:.2f}x** |",
        f"| Median / P75 / P90 Position Wt | {c4['med_wt']:.1f}% / {c4['p75_wt']:.1f}% / {c4['p90_wt']:.1f}% | **{w4['med_wt']:.1f}% / {w4['p75_wt']:.1f}% / {w4['p90_wt']:.1f}%** |",
        f"| Max Single-Stock Wt (drift) | {c4['max_wt']:.1f}% | **{w4['max_wt']:.1f}%** |",
        f"| Avg Core Winners (>5%) / Max >8% | {c4['avg_core_gt5']:.1f} / {c4['max_gt8']} | **{w4['avg_core_gt5']:.1f} / {w4['max_gt8']}** |",
        f"| Max Sector Weight Observed | {c4['max_sec_wt']:.1f}% | **{w4['max_sec_wt']:.1f}%** |",
        f"| Avg Hold Days / Trades per Month | {c4['avg_hold_d']:.0f}d / {c4['trades_mo']:.1f} | **{w4['avg_hold_d']:.0f}d / {w4['trades_mo']:.1f}** |",
        "",
    ]
    md6 = "\n".join(md6_lines)

    header = [
        f"# Holistic End-to-End System Audit ({datetime.date.today()})",
        "",
        f"- **Engine:** v1.4.7 leak-free walk-forward (60/40 split, `sec-weight-asym`, `p_cut={p_cut:.3f}`, `p_strong={p_strong:.3f}`)",
        f"- **Candidate Pool:** {len(cand)} Stage-2 top-20% signals (`2022-01-01` → `{max_dt.date()}`)",
        f"- **Holistic Winner:** `{winner['name']}`",
        "",
    ]
    full_md = "\n".join(header) + "\n" + md1 + "\n" + md2 + "\n" + md3 + "\n" + md4 + "\n" + md5 + "\n" + md6

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"holistic_system_audit_{datetime.date.today()}.md"
    out_path.write_text(full_md, encoding="utf-8")

    print("\n" + full_md)
    print(f"Saved report to: {out_path}")


if __name__ == "__main__":
    main()
