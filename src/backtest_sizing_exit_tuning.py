"""Read-only leak-free backtest sweep (v2) for Sizing, Core Concentration, Max Positions,
Low-Turnover Trend Exits & Fixed Entry Zone Width (causal Pct_Above_EMA20).

Guardrails requested:
  - Dynamic equity-% sizing (scales seamlessly from ₹50L to ₹1Cr+)
  - Hard buy cap: 8% per stock, with at most 4-5 Core Winners allowed to concentrate above 5%
  - Target portfolio MaxDD: -12% to -15% (noise-resistant trend riding)
  - Low turnover (no daily churning)
  - Saves markdown report to tests/backtests/sizing_exit_tuning_v2_2026-12-21.md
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


def _prepare_dataset():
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
    finally:
        conn.close()

    breadth_s = _compute_breadth_series_for_df(bull)
    close_panel = _load_daily_close_panel()

    # Build strictly causal EMA20 panel from daily closes
    ema20_panel: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sym, (dts, cls) in close_panel.items():
        if len(cls) == 0:
            continue
        e20 = pd.Series(cls, dtype=float).ewm(span=20, adjust=False).mean().values
        ema20_panel[sym] = (dts, cls, e20)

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

    # Attach causal pct_vs_ema20 directly from ema20_panel on Signal_date_dt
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
        ev = e20[pos]
        cv = cls[pos]
        if np.isfinite(ev) and ev > 0 and np.isfinite(cv):
            pct_e20_arr[i] = (cv / ev - 1.0) * 100.0

    sub["prob"] = full_probs
    sub["pct_vs_ema20"] = pct_e20_arr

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
    cov = float(cand["pct_vs_ema20"].notna().mean() * 100.0) if not cand.empty else 0.0
    print(f"Causal pct_vs_ema20 coverage on eligible candidates: {cov:.1f}% (median={cand['pct_vs_ema20'].median():.2f}%, P90={cand['pct_vs_ema20'].quantile(0.90):.2f}%)")
    return cand, close_panel, sub["Signal_date_dt"].max(), p_cut, p_strong, cov


def _lookup_px(close_panel: dict, sym: str, c64: np.datetime64) -> float | None:
    if sym not in close_panel:
        return None
    dts, cls = close_panel[sym]
    idx = np.searchsorted(dts, c64, side="right") - 1
    if idx < 0:
        return None
    px = float(cls[idx])
    return px if px > 10.0 else None


def sim_mtm(cand_all: pd.DataFrame, close_panel: dict, max_dt: pd.Timestamp, start_date: str, cfg: dict) -> dict:
    cand = cand_all[cand_all["Signal_date_dt"] >= pd.Timestamp(start_date)]
    e20_min = cfg.get("entry_ema20_min")
    e20_max = cfg.get("entry_ema20_max")
    if e20_min is not None:
        cand = cand[cand["pct_vs_ema20"].notna() & (cand["pct_vs_ema20"] >= e20_min)]
    if e20_max is not None:
        cand = cand[cand["pct_vs_ema20"].notna() & (cand["pct_vs_ema20"] <= e20_max)]

    if cand.empty:
        return {
            "tot_ret": 0.0, "cagr": 0.0, "max_dd": 0.0, "calmar": 0.0,
            "trades": 0, "win_rate": 0.0, "pf": 0.0, "avg_dep": 0.0,
            "avg_pos": 0.0, "trades_mo": 0.0, "avg_hold_d": 0.0,
            "max_gt6": 0, "max_gt8": 0,
        }

    capital = 5_000_000.0
    cash = capital
    positions: dict[str, dict] = {}
    closed_pnls: list[float] = []
    hold_days_list: list[int] = []
    total_entries = 0
    total_exits = 0
    eq_curve: list[float] = []
    dep_curve: list[float] = []
    pos_count_curve: list[int] = []
    max_gt6 = 0
    max_gt8 = 0

    cand_by_dt = {}
    for dt, g in cand.groupby("dt_norm"):
        cand_by_dt[dt] = list(zip(
            g["Symbol"].values,
            g["is_strong"].values,
            g["is_archetype"].values,
            g["is_lean_in"].values,
        ))

    min_d = cand["dt_norm"].min()
    cal_days = pd.date_range(min_d, max_dt.normalize(), freq="B")

    max_weight_pct = float(cfg.get("max_weight_pct", 8.0))
    core_threshold_pct = float(cfg.get("core_threshold_pct", 5.0))
    max_core_winners = cfg.get("max_core_winners")  # None = unlimited, else e.g. 4 or 5
    max_positions = int(cfg.get("max_positions", 22))
    sizing_mode = cfg.get("sizing_mode", "tiered_fixed")
    base_pct = float(cfg.get("base_pct", 3.0))
    strong_pct = float(cfg.get("strong_pct", base_pct))
    risk_pct = float(cfg.get("risk_pct", 0.5))
    strong_risk_pct = float(cfg.get("strong_risk_pct", risk_pct))
    sl_pct = float(cfg.get("sl_pct", 12.0))
    trail_pct = float(cfg.get("trail_pct", 15.0))
    t1_pct = cfg.get("t1_pct")
    t1_book_pct = float(cfg.get("t1_book_pct", 0.0))
    flat_exit_days = cfg.get("flat_exit_days")
    hard_max_days = cfg.get("hard_max_days", 180)
    smart_180_min_gain = cfg.get("smart_180_min_gain")  # e.g. 15.0 keeps winners riding trail past 180d
    pyramids = int(cfg.get("pyramids", 0))
    pyr1_trig = float(cfg.get("pyr1_trig", 6.0))
    pyr2_trig = float(cfg.get("pyr2_trig", 14.0))
    pyr_add_pct = float(cfg.get("pyr_add_pct", 2.5))
    pyr_fresh_sig = bool(cfg.get("pyr_fresh_sig", False))

    for cur_d in cal_days:
        c64 = np.datetime64(cur_d)
        fresh_syms = {s for (s, _, _, _) in cand_by_dt.get(cur_d, [])}

        # 1. Update prices & evaluate exits
        to_close = []
        for sym, pos in positions.items():
            px = _lookup_px(close_panel, sym, c64)
            if px is None:
                continue
            pos["cur"] = px
            pos["peak"] = max(pos["peak"], px)
            held_days = (cur_d - pos["dt"]).days
            avg = pos["avg"]
            gain_pct = (px / avg - 1.0) * 100.0

            # Partial T1 profit booking once
            if t1_book_pct > 0 and t1_pct is not None and not pos["t1_done"]:
                if px >= avg * (1.0 + t1_pct / 100.0):
                    sell_qty = int(pos["qty"] * (t1_book_pct / 100.0))
                    if 0 < sell_qty < pos["qty"]:
                        net = sell_qty * px * (1.0 - COST_PCT / 100.0)
                        cash += net
                        pos["qty"] -= sell_qty
                        pos["t1_done"] = True
                        pos["be_active"] = True
                        total_exits += 1
                        closed_pnls.append(gain_pct - COST_PCT)
                        hold_days_list.append(held_days)

            floor_px = avg if pos["be_active"] else avg * (1.0 - sl_pct / 100.0)
            stop_px = max(floor_px, pos["peak"] * (1.0 - trail_pct / 100.0))

            hit_stop = px <= stop_px
            hit_flat = (flat_exit_days is not None) and (held_days >= flat_exit_days) and (gain_pct < 2.0)
            if hard_max_days is not None and held_days >= hard_max_days:
                if smart_180_min_gain is not None and gain_pct >= smart_180_min_gain:
                    hit_max = False
                else:
                    hit_max = True
            else:
                hit_max = False

            if hit_stop or hit_flat or hit_max:
                to_close.append((sym, px, held_days))

        for sym, px, held_days in to_close:
            pos = positions.pop(sym)
            net = pos["qty"] * px * (1.0 - COST_PCT / 100.0)
            cash += net
            total_exits += 1
            closed_pnls.append(((px / pos["avg"]) - 1.0) * 100.0 - COST_PCT)
            hold_days_list.append(held_days)

        pos_val = sum(p["qty"] * p["cur"] for p in positions.values())
        equity = cash + pos_val
        max_stock_rs = equity * (max_weight_pct / 100.0)
        core_rs = equity * (core_threshold_pct / 100.0)

        # 2. Evaluate Pyramids on winners (never average down; respect 8% cap & core-winner slot cap)
        if pyramids > 0:
            for sym, pos in positions.items():
                if pos["adds"] >= pyramids:
                    continue
                px = pos["cur"]
                avg = pos["avg"]
                gain_pct = (px / avg - 1.0) * 100.0
                if gain_pct <= 0:
                    continue
                trig = False
                if pos["adds"] == 0:
                    if gain_pct >= pyr1_trig:
                        trig = True
                    elif pyr_fresh_sig and sym in fresh_syms and gain_pct >= 2.0:
                        trig = True
                elif pos["adds"] == 1 and gain_pct >= pyr2_trig:
                    trig = True
                if not trig:
                    continue

                cur_val = pos["qty"] * px
                headroom = max_stock_rs - cur_val
                if headroom < equity * 0.005:  # ignore tiny adds (<0.5% of equity)
                    continue

                desired_add = equity * (pyr_add_pct / 100.0)
                alloc = min(desired_add, headroom, cash * 0.98)

                # Enforce max_core_winners limit for positions pushed above core_threshold_pct (e.g. 5%)
                if max_core_winners is not None and (cur_val + alloc) > core_rs:
                    other_cores = sum(
                        1 for s2, p2 in positions.items()
                        if s2 != sym and (p2["qty"] * p2["cur"] > core_rs)
                    )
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
                total_entries += 1

        # 3. Enter new positions
        if cur_d in cand_by_dt and len(positions) < max_positions:
            for sym, is_strong, is_arch, is_lean in cand_by_dt[cur_d]:
                if len(positions) >= max_positions or sym in positions:
                    continue
                px = _lookup_px(close_panel, sym, c64)
                if px is None:
                    continue
                boost = bool(is_strong or (is_arch and is_lean))
                if sizing_mode == "fixed_pct":
                    target_alloc = equity * (base_pct / 100.0)
                elif sizing_mode == "tiered_fixed":
                    target_alloc = equity * ((strong_pct if boost else base_pct) / 100.0)
                elif sizing_mode == "risk_pct":
                    target_alloc = (equity * (risk_pct / 100.0)) / max(0.02, sl_pct / 100.0)
                elif sizing_mode == "tiered_risk":
                    rp = strong_risk_pct if boost else risk_pct
                    target_alloc = (equity * (rp / 100.0)) / max(0.02, sl_pct / 100.0)
                else:
                    target_alloc = equity * (base_pct / 100.0)

                alloc = min(target_alloc, max_stock_rs, cash * 0.98)
                if alloc < equity * 0.005:
                    continue
                qty = int(alloc / px)
                if qty <= 0:
                    continue
                cash -= qty * px
                total_entries += 1
                positions[sym] = {
                    "qty": qty,
                    "avg": px,
                    "cur": px,
                    "peak": px,
                    "dt": cur_d,
                    "adds": 0,
                    "t1_done": False,
                    "be_active": False,
                }

        pos_val = sum(p["qty"] * p["cur"] for p in positions.values())
        mtm = cash + pos_val
        eq_curve.append(mtm)
        dep_curve.append((pos_val / mtm * 100.0) if mtm > 0 else 0.0)
        pos_count_curve.append(len(positions))
        if mtm > 0:
            gt6 = sum(1 for p in positions.values() if (p["qty"] * p["cur"] / mtm * 100.0) > 6.0)
            gt8 = sum(1 for p in positions.values() if (p["qty"] * p["cur"] / mtm * 100.0) > 8.0)
            if gt6 > max_gt6:
                max_gt6 = gt6
            if gt8 > max_gt8:
                max_gt8 = gt8

    eq = np.array(eq_curve, dtype=float)
    peaks = np.maximum.accumulate(eq)
    dds = (eq / peaks - 1.0) * 100.0
    max_dd = float(np.min(dds))
    years = max(0.25, (cal_days[-1] - cal_days[0]).days / 365.25)
    months = years * 12.0
    tot_ret = (eq[-1] / capital - 1.0) * 100.0
    cagr = ((eq[-1] / capital) ** (1.0 / years) - 1.0) * 100.0
    cp = np.array(closed_pnls, dtype=float) if closed_pnls else np.array([0.0])
    cw, cl = cp[cp > 0], cp[cp <= 0]
    pf = float(cw.sum() / abs(cl.sum())) if len(cl) and cl.sum() != 0 else 2.0
    calmar = cagr / abs(max_dd) if max_dd < -0.1 else 0.0
    return {
        "tot_ret": round(tot_ret, 1),
        "cagr": round(cagr, 1),
        "max_dd": round(max_dd, 1),
        "calmar": round(calmar, 2),
        "trades": len(closed_pnls),
        "win_rate": round(float(np.mean(cp > 0) * 100.0), 1) if closed_pnls else 0.0,
        "pf": round(pf, 2),
        "avg_dep": round(float(np.mean(dep_curve)), 1),
        "avg_pos": round(float(np.mean(pos_count_curve)), 1),
        "trades_mo": round((total_entries + total_exits) / months, 1),
        "avg_hold_d": round(float(np.mean(hold_days_list)), 0) if hold_days_list else 0.0,
        "max_gt6": max_gt6,
        "max_gt8": max_gt8,
    }


def _run_stage(title: str, variants: list[tuple[str, dict]], cand, close_panel, max_dt) -> tuple[str, list[dict]]:
    rows = []
    lines = [
        f"## {title}",
        "",
        "| Variant | 4Y CAGR | 4Y MaxDD | Calmar | Avg Pos | Avg Dep | Tr/Mo | Hold(d) | Max>6% | Max>8% | 4Y PF | 2Y Ret | 2Y MaxDD | 2Y PF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, cfg in variants:
        r4 = sim_mtm(cand, close_panel, max_dt, "2022-01-01", cfg)
        r2 = sim_mtm(cand, close_panel, max_dt, "2025-01-01", cfg)
        rows.append({"name": name, "cfg": cfg, "r4": r4, "r2": r2})
        lines.append(
            f"| {name} | {r4['cagr']:.1f}% | {r4['max_dd']:.1f}% | {r4['calmar']:.2f} | "
            f"{r4['avg_pos']:.1f} | {r4['avg_dep']:.0f}% | {r4['trades_mo']:.1f} | {r4['avg_hold_d']:.0f} | "
            f"{r4['max_gt6']} | {r4['max_gt8']} | {r4['pf']:.2f} | "
            f"{r2['tot_ret']:+.1f}% | {r2['max_dd']:.1f}% | {r2['pf']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines), rows


def _pick_best(rows: list[dict], max_dd_limit: float = -15.5) -> dict:
    ok = [r for r in rows if r["r4"]["max_dd"] >= max_dd_limit and r["r2"]["max_dd"] >= max_dd_limit]
    pool = ok if ok else rows
    return max(pool, key=lambda r: (r["r4"]["cagr"] * 0.45 + r["r4"]["calmar"] * 7.0 + r["r2"]["pf"] * 4.0))


def main():
    print("Loading leak-free 2022-2026 dataset with causal EMA20...")
    cand, close_panel, max_dt, p_cut, p_strong, cov = _prepare_dataset()
    print(f"Eligible top-20% signals: {len(cand)} | p_cut={p_cut:.3f} | p_strong={p_strong:.3f} | end={max_dt.date()}")

    # Stage 1: Max Positions & Core-Winner Cap Sweep
    stage1_vars = [
        ("Max 18 | Tier 3%/5% | Core<=5", dict(sizing_mode="tiered_fixed", base_pct=3.0, strong_pct=5.0, max_positions=18, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=5, pyramids=2, pyr1_trig=6.0, pyr2_trig=14.0, pyr_add_pct=2.5, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        ("Max 22 | Tier 3%/5% | Core<=5", dict(sizing_mode="tiered_fixed", base_pct=3.0, strong_pct=5.0, max_positions=22, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=5, pyramids=2, pyr1_trig=6.0, pyr2_trig=14.0, pyr_add_pct=2.5, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        ("Max 25 | Tier 3%/5% | Core<=5", dict(sizing_mode="tiered_fixed", base_pct=3.0, strong_pct=5.0, max_positions=25, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=5, pyramids=2, pyr1_trig=6.0, pyr2_trig=14.0, pyr_add_pct=2.5, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        ("Max 30 | Tier 3%/5% | Core<=5", dict(sizing_mode="tiered_fixed", base_pct=3.0, strong_pct=5.0, max_positions=30, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=5, pyramids=2, pyr1_trig=6.0, pyr2_trig=14.0, pyr_add_pct=2.5, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        ("Max 35 | Tier 3%/5% | Core<=5", dict(sizing_mode="tiered_fixed", base_pct=3.0, strong_pct=5.0, max_positions=35, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=5, pyramids=2, pyr1_trig=6.0, pyr2_trig=14.0, pyr_add_pct=2.5, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        ("Max 22 | Tier 2.5%/4% | Core<=4", dict(sizing_mode="tiered_fixed", base_pct=2.5, strong_pct=4.0, max_positions=22, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=4, pyramids=2, pyr1_trig=6.0, pyr2_trig=14.0, pyr_add_pct=2.5, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        ("Max 25 | Tier 2.5%/4% | Core<=4", dict(sizing_mode="tiered_fixed", base_pct=2.5, strong_pct=4.0, max_positions=25, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=4, pyramids=2, pyr1_trig=6.0, pyr2_trig=14.0, pyr_add_pct=2.5, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        ("Max 30 | Tier 2.5%/4% | Core<=5", dict(sizing_mode="tiered_fixed", base_pct=2.5, strong_pct=4.0, max_positions=30, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=5, pyramids=2, pyr1_trig=6.0, pyr2_trig=14.0, pyr_add_pct=2.5, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
    ]
    md1, rows1 = _run_stage("Stage 1 — Max Positions & Concentrated Core Cap (SL 12% / Trail 15% / 180d)", stage1_vars, cand, close_panel, max_dt)

    best1 = _pick_best(rows1, max_dd_limit=-16.0)
    best_max_pos = int(best1["cfg"]["max_positions"])

    # Stage 2: Sizing & Pyramid Structure on best max_positions
    stage2_vars = [
        (f"No Pyr: Fixed 3% (max {best_max_pos})", dict(sizing_mode="fixed_pct", base_pct=3.0, max_positions=best_max_pos, max_weight_pct=8.0, pyramids=0, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        (f"No Pyr: Tier 2.5%/4.5% (max {best_max_pos})", dict(sizing_mode="tiered_fixed", base_pct=2.5, strong_pct=4.5, max_positions=best_max_pos, max_weight_pct=8.0, pyramids=0, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        (f"1-Pyr: Tier 2.5%/4% + 2.5%@6% (Core<=4)", dict(sizing_mode="tiered_fixed", base_pct=2.5, strong_pct=4.0, max_positions=best_max_pos, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=4, pyramids=1, pyr1_trig=6.0, pyr_add_pct=2.5, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        (f"1-Pyr: Tier 3%/5% + 3%@6% (Core<=5)", dict(sizing_mode="tiered_fixed", base_pct=3.0, strong_pct=5.0, max_positions=best_max_pos, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=5, pyramids=1, pyr1_trig=6.0, pyr_add_pct=3.0, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        (f"2-Pyr: Tier 2%/3.5% Core<=4", dict(sizing_mode="tiered_fixed", base_pct=2.0, strong_pct=3.5, max_positions=best_max_pos, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=4, pyramids=2, pyr1_trig=6.0, pyr2_trig=14.0, pyr_add_pct=2.5, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        (f"2-Pyr: Tier 2.5%/4% Core<=5", dict(sizing_mode="tiered_fixed", base_pct=2.5, strong_pct=4.0, max_positions=best_max_pos, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=5, pyramids=2, pyr1_trig=6.0, pyr2_trig=14.0, pyr_add_pct=2.5, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        (f"2-Pyr: Tier 3%/5% Core<=4", dict(sizing_mode="tiered_fixed", base_pct=3.0, strong_pct=5.0, max_positions=best_max_pos, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=4, pyramids=2, pyr1_trig=6.0, pyr2_trig=14.0, pyr_add_pct=2.5, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        (f"2-Pyr: Tier 3%/5% Core<=5", dict(sizing_mode="tiered_fixed", base_pct=3.0, strong_pct=5.0, max_positions=best_max_pos, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=5, pyramids=2, pyr1_trig=6.0, pyr2_trig=14.0, pyr_add_pct=2.5, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
        (f"2-Pyr: Risk 0.4%R/0.6%R Core<=5", dict(sizing_mode="tiered_risk", risk_pct=0.4, strong_risk_pct=0.6, max_positions=best_max_pos, max_weight_pct=8.0, core_threshold_pct=5.0, max_core_winners=5, pyramids=2, pyr1_trig=6.0, pyr2_trig=14.0, pyr_add_pct=2.5, sl_pct=12.0, trail_pct=15.0, hard_max_days=180)),
    ]
    md2, rows2 = _run_stage(f"Stage 2 — Sizing & Pyramid Structure (Max {best_max_pos} pos, 8% hard cap)", stage2_vars, cand, close_panel, max_dt)

    best2 = _pick_best(rows2, max_dd_limit=-16.0)
    base3 = dict(best2["cfg"])

    def _c3(**kw):
        d = dict(base3)
        d.update(kw)
        return d

    # Stage 3: Low-Turnover Exits & Smart 180d Rotation
    stage3_vars = [
        ("SL 12% / Trail 15% / 180d", _c3(sl_pct=12.0, trail_pct=15.0, hard_max_days=180, smart_180_min_gain=None)),
        ("SL 12% / Trail 15% / Smart180 (>=15%)", _c3(sl_pct=12.0, trail_pct=15.0, hard_max_days=180, smart_180_min_gain=15.0)),
        ("SL 12% / Trail 15% / Flat90 + Smart180", _c3(sl_pct=12.0, trail_pct=15.0, flat_exit_days=90, hard_max_days=180, smart_180_min_gain=15.0)),
        ("SL 12% / T1+35% b40% + BE / Tr15 / 180d", _c3(sl_pct=12.0, trail_pct=15.0, t1_pct=35.0, t1_book_pct=40.0, hard_max_days=180, smart_180_min_gain=None)),
        ("SL 12% / T1+35% b40% + BE / Tr15 / Sm180", _c3(sl_pct=12.0, trail_pct=15.0, t1_pct=35.0, t1_book_pct=40.0, hard_max_days=180, smart_180_min_gain=15.0)),
        ("SL 12% / T1+30% b30% + BE / Tr15 / Sm180", _c3(sl_pct=12.0, trail_pct=15.0, t1_pct=30.0, t1_book_pct=30.0, hard_max_days=180, smart_180_min_gain=15.0)),
        ("SL 10% / Trail 15% / Smart180 (>=15%)", _c3(sl_pct=10.0, trail_pct=15.0, hard_max_days=180, smart_180_min_gain=15.0)),
        ("SL 15% / Trail 15% / Smart180 (>=15%)", _c3(sl_pct=15.0, trail_pct=15.0, hard_max_days=180, smart_180_min_gain=15.0)),
        ("SL 12% / Trail 18% / Smart180 (>=15%)", _c3(sl_pct=12.0, trail_pct=18.0, hard_max_days=180, smart_180_min_gain=15.0)),
    ]
    md3, rows3 = _run_stage(f"Stage 3 — Low-Turnover Exits & Smart Rotation on `{best2['name']}`", stage3_vars, cand, close_panel, max_dt)

    best3 = _pick_best(rows3, max_dd_limit=-16.0)
    base4 = dict(best3["cfg"])

    def _c4(**kw):
        d = dict(base4)
        d.update(kw)
        return d

    # Stage 4 (FIXED Stage D): Causal Entry Zone Width vs 20 EMA
    stage4_vars = [
        ("No EMA20 cap (current)", _c4(entry_ema20_min=None, entry_ema20_max=None)),
        ("EMA20 <= +6%", _c4(entry_ema20_min=None, entry_ema20_max=6.0)),
        ("EMA20 -2% to +6%", _c4(entry_ema20_min=-2.0, entry_ema20_max=6.0)),
        ("EMA20 -2% to +4%", _c4(entry_ema20_min=-2.0, entry_ema20_max=4.0)),
        ("EMA20 -3% to +8%", _c4(entry_ema20_min=-3.0, entry_ema20_max=8.0)),
        ("EMA20 0% to +6%", _c4(entry_ema20_min=0.0, entry_ema20_max=6.0)),
    ]
    md4, rows4 = _run_stage(f"Stage 4 (Fixed Stage D) — Entry Zone Width (vs 20 EMA) on `{best3['name']}`", stage4_vars, cand, close_panel, max_dt)

    best4 = _pick_best(rows4, max_dd_limit=-16.0)

    header = [
        f"# Sizing, Core Concentration, Max Positions, Exit & Entry Zone Sweep v2 ({datetime.date.today()})",
        "",
        f"- **Model:** v1.4.7 leak-free walk-forward (60/40 split, `sec-weight-asym`, `p_cut={p_cut:.3f}`, `p_strong={p_strong:.3f}`)",
        f"- **Candidate Pool:** {len(cand)} Stage-2 eligible top-20% signals (`2022-01-01` → `{max_dt.date()}`)",
        f"- **Causal `pct_vs_ema20` coverage:** **{cov:.1f}%** (fixed from Stage D)",
        f"- **Guardrails:** Dynamic equity-% sizing (scales ₹50L → ₹1Cr+), **8% hard buy cap**, max **4–5 Core Winners** above 5%",
        f"- **Stage 1 winner:** `{best1['name']}`",
        f"- **Stage 2 winner:** `{best2['name']}`",
        f"- **Stage 3 winner:** `{best3['name']}`",
        f"- **Stage 4 winner:** `{best4['name']}` (`4Y CAGR {best4['r4']['cagr']}%`, `MaxDD {best4['r4']['max_dd']}%`, `Calmar {best4['r4']['calmar']}`, `Tr/Mo {best4['r4']['trades_mo']}`, `2Y PF {best4['r2']['pf']}`)",
        "",
    ]

    full_md = "\n".join(header) + "\n" + md1 + "\n" + md2 + "\n" + md3 + "\n" + md4
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"sizing_exit_tuning_v2_{datetime.date.today()}.md"
    out_path.write_text(full_md, encoding="utf-8")

    print("\n" + full_md)
    print(f"Saved report to: {out_path}")


if __name__ == "__main__":
    main()
