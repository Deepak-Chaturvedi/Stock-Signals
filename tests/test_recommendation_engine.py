import sqlite3
import pandas as pd
import numpy as np

from src.recommendation_engine import (
    FEATURE_COLS,
    compute_historical_signal_stats,
    compute_signal_breadth_regime,
    _build_symbol_history_lookup,
    _compute_freshness_adj,
    get_symbol_matured_history,
    evaluate_live_status_and_action,
    generate_recommendations,
)
from src.accumulation_signal import calculate_rsi
from src.signal_returns import simulate_daily_exits, _upsert_signal_returns


def _create_mock_db(tmp_path):
    db_path = str(tmp_path / "test_stocks.db")
    conn = sqlite3.connect(db_path)

    # STOCK_DETAILS
    pd.DataFrame([
        {"SYMBOL": "AAA", "COMPANY_NAME": "AAA Ltd", "EXCHANGE": "NSE", "UPDATE_DATE": "2026-12-11"},
        {"SYMBOL": "BBB", "COMPANY_NAME": "BBB Ltd", "EXCHANGE": "NSE", "UPDATE_DATE": "2026-12-11"},
        {"SYMBOL": "CCC", "COMPANY_NAME": "CCC Ltd", "EXCHANGE": "NSE", "UPDATE_DATE": "2026-12-11"},
        {"SYMBOL": "OLD", "COMPANY_NAME": "OLD Ltd", "EXCHANGE": "NSE", "UPDATE_DATE": "2026-12-11"},
    ]).to_sql("STOCK_DETAILS", conn, index=False)

    # STOCK_PRICES: purposely omit BBB to test fallback chain
    pd.DataFrame([
        {"SYMBOL": "AAA", "Close": 101.0, "Date": "2026-12-11"},
        {"SYMBOL": "CCC", "Close": 125.0, "Date": "2026-12-11"},
    ]).to_sql("STOCK_PRICES", conn, index=False)

    # SIGNAL_ACCUMULATION_STEADY (includes PENNY < Rs.10 to test filter)
    pd.DataFrame([
        {"Symbol": "AAA", "Date": "2026-12-10", "Close": 100.0, "RSI": 60.0, "AD_Slope": 0.08, "Avg_Volume_Spike": 1.3, "Accum_Score": 82.0, "Signal_Stage": "Steady Accumulation"},
        {"Symbol": "BBB", "Date": "2026-12-09", "Close": 200.0, "RSI": 58.0, "AD_Slope": 0.06, "Avg_Volume_Spike": 1.2, "Accum_Score": 75.0, "Signal_Stage": "Early Accumulation"},
        {"Symbol": "PENNY", "Date": "2026-12-10", "Close": 6.5, "RSI": 60.0, "AD_Slope": 0.08, "Avg_Volume_Spike": 1.3, "Accum_Score": 85.0, "Signal_Stage": "Steady Accumulation"},
        {"Symbol": "OLD", "Date": "2025-01-05", "Close": 50.0, "RSI": 55.0, "AD_Slope": 0.05, "Avg_Volume_Spike": 1.1, "Accum_Score": 60.0, "Signal_Stage": "Accumulation"},
    ]).to_sql("SIGNAL_ACCUMULATION_STEADY", conn, index=False)

    # SIGNAL_EMA_CROSS (includes an older Death cross for AAA to verify 1-row-per-Symbol dedup)
    pd.DataFrame([
        {"Symbol": "CCC", "Date_2": "2026-12-08", "signal_2": "Golden cross", "Price_2": 100.0, "Vol2": 2.1, "Mom2": 15.0},
        {"Symbol": "AAA", "Date_2": "2026-06-01", "signal_2": "Death cross", "Price_2": 90.0, "Vol2": 1.5, "Mom2": -5.0},
    ]).to_sql("SIGNAL_EMA_CROSS", conn, index=False)

    # SIGNAL_RETURNS: mix of matured 2024/2025/2026 rows + immature NULL rows
    sr_rows = []
    base_dt = pd.Timestamp("2025-06-01")
    for i in range(60):
        d = (base_dt + pd.Timedelta(days=i * 3)).strftime("%Y-%m-%d")
        is_win = (i % 2 == 0)
        sr_rows.append({
            "Symbol": f"HIST{i % 10}",
            "Signal_Type": "Golden cross" if i % 2 == 0 else "Accumulation",
            "Signal_date": d,
            "Signal_Rank": (i % 5) + 1,
            "ret_2w": 5.0 if is_win else -3.0,
            "ret_2w_dd": -1.5 if is_win else -5.5,
            "ret_2w_max": 8.0 if is_win else 1.0,
            "ret_2w_time_to_peak": 10.0,
            "ret_1m": 10.0 if is_win else -4.0,
            "ret_1m_dd": -2.0 if is_win else -8.0,
            "ret_1m_max": 14.0 if is_win else 2.0,
            "ret_1m_time_to_peak": 20.0,
            "ret_3m": 22.0 if is_win else -6.0,
            "ret_3m_dd": -4.0 if is_win else -12.0,
            "ret_3m_max": 28.0 if is_win else 3.0,
            "ret_3m_time_to_peak": 65.0,
            "ret_6m": 25.0 if is_win else -8.0,
            "ret_6m_dd": -6.0 if is_win else -15.0,
            "ret_6m_max": 30.0 if is_win else 5.0,
            "ret_6m_time_to_peak": 120.0,
            "ret_1y": None,
            "ret_1y_dd": None,
            "ret_1y_max": None,
            "ret_1y_time_to_peak": None,
            "ret_sinceSignal_dd": -4.0 if is_win else -12.0,
            "ret_sinceSignal_max_price": 120.0,
            "current_price": 110.0,
        })

    # Add 5 immature NULL rows for Accumulation (must NOT lower win rate!)
    for j in range(5):
        sr_rows.append({
            "Symbol": f"IMM{j}",
            "Signal_Type": "Accumulation",
            "Signal_date": "2026-12-10",
            "Signal_Rank": 1,
            "ret_2w": None, "ret_2w_dd": None, "ret_2w_max": None, "ret_2w_time_to_peak": None,
            "ret_1m": None, "ret_1m_dd": None, "ret_1m_max": None, "ret_1m_time_to_peak": None,
            "ret_3m": None, "ret_3m_dd": None, "ret_3m_max": None, "ret_3m_time_to_peak": None,
            "ret_6m": None, "ret_6m_dd": None, "ret_6m_max": None, "ret_6m_time_to_peak": None,
            "ret_1y": None, "ret_1y_dd": None, "ret_1y_max": None, "ret_1y_time_to_peak": None,
            "ret_sinceSignal_dd": None,
            "ret_sinceSignal_max_price": None,
            "current_price": 100.0,
        })

    # Add BBB current_price in SIGNAL_RETURNS for fallback test
    sr_rows.append({
        "Symbol": "BBB",
        "Signal_Type": "Early Accumulation",
        "Signal_date": "2026-12-09",
        "Signal_Rank": 1,
        "ret_2w": None, "ret_2w_dd": None, "ret_2w_max": None, "ret_2w_time_to_peak": None,
        "ret_1m": None, "ret_1m_dd": None, "ret_1m_max": None, "ret_1m_time_to_peak": None,
        "ret_3m": None, "ret_3m_dd": None, "ret_3m_max": None, "ret_3m_time_to_peak": None,
        "ret_6m": None, "ret_6m_dd": None, "ret_6m_max": None, "ret_6m_time_to_peak": None,
        "ret_1y": None, "ret_1y_dd": None, "ret_1y_max": None, "ret_1y_time_to_peak": None,
        "ret_sinceSignal_dd": None,
        "ret_sinceSignal_max_price": 205.0,
        "current_price": 203.0,
    })

    pd.DataFrame(sr_rows).to_sql("SIGNAL_RETURNS", conn, index=False)
    conn.commit()
    conn.close()
    return db_path


def test_null_exclusion_and_bayesian_shrinkage(tmp_path):
    db_path = _create_mock_db(tmp_path)
    conn = sqlite3.connect(db_path)
    stats = compute_historical_signal_stats(conn)
    conn.close()

    # Golden cross had 30 wins out of 30 matured -> 100% win rate
    assert stats["Golden cross"]["win_rate_1m"] == 100.0
    # Accumulation had 30 losses out of 30 matured + 5 NULLs -> NULLs excluded, 0% win rate
    assert stats["Accumulation"]["win_rate_1m"] == 0.0
    # Early/Steady Accumulation (0 matured) should shrink to parent Accumulation, NOT 50%
    assert stats["Early Accumulation"]["win_rate_1m"] == stats["Accumulation"]["win_rate_1m"]
    assert stats["Steady Accumulation"]["win_rate_1m"] == stats["Accumulation"]["win_rate_1m"]


def test_strictly_non_overlapping_symbol_history():
    sr_df = pd.DataFrame([
        {"Symbol": "XYZ", "Signal_Type": "Golden cross", "Signal_date": "2026-01-01", "ret_1m": 12.0, "ret_3m": 25.0, "ret_1m_max": 15.0, "ret_1m_dd": -2.0, "ret_3m_max": 30.0, "ret_3m_dd": -4.0},
        {"Symbol": "XYZ", "Signal_Type": "Accumulation", "Signal_date": "2026-01-15", "ret_1m": -5.0, "ret_3m": -10.0, "ret_1m_max": 2.0, "ret_1m_dd": -6.0, "ret_3m_max": 3.0, "ret_3m_dd": -12.0},
    ])
    sr_df["Signal_date_dt"] = pd.to_datetime(sr_df["Signal_date"])
    lookup = _build_symbol_history_lookup(sr_df)

    # On 2026-01-20 (only 19 days after Jan 1), 1M has NOT matured yet -> prior_n == 0
    h_unmatured = get_symbol_matured_history(lookup, "XYZ", "2026-01-20", "Accumulation", 30)
    assert h_unmatured["prior_n"] == 0
    assert h_unmatured["is_cluster_30d"] == 1

    # On 2026-02-05 (35 days after Jan 1, 21 days after Jan 15), only Jan 1 1M has matured -> prior_n == 1
    h_matured = get_symbol_matured_history(lookup, "XYZ", "2026-02-05", "Accumulation", 30)
    assert h_matured["prior_n"] == 1
    assert h_matured["prior_avg_ret"] == 12.0


def test_live_status_and_action_transitions():
    # 1. In Entry Zone + Strong Buy
    st, act, _ = evaluate_live_status_and_action("Golden cross", 85.0, 3.0, 100.0, 101.0, 103.0, 120.0, 89.0, 10.0, 2.0, 2, 90)
    assert st == "IN ENTRY ZONE" and act == "STRONG BUY"

    # 2. Extended above Entry Zone:
    #    - with live R:R >= 1.0 (t1=126, cur=106, sl=89 => live_rr=1.18) and ultra-strong score -> EXTENDED — BUY / STRONG BUY
    st, act, sz = evaluate_live_status_and_action("Golden cross", 85.0, 3.0, 100.0, 106.0, 103.0, 126.0, 89.0, 10.0, 2.0, 5, 90)
    assert st == "EXTENDED — BUY" and act == "STRONG BUY" and sz == "Half (Extended)"
    #    - with live R:R < 1.0 (t1=120 => live_rr=0.82) -> HOLD
    st, act, sz = evaluate_live_status_and_action("Golden cross", 85.0, 3.0, 100.0, 106.0, 103.0, 120.0, 89.0, 10.0, 2.0, 5, 90)
    assert st == "EXTENDED — WAIT" and act == "HOLD" and sz == "Wait Pullback"
    #    - marginal score -> HOLD
    st, act, sz = evaluate_live_status_and_action("Golden cross", 55.0, 0.2, 100.0, 106.0, 103.0, 126.0, 89.0, 10.0, 2.0, 5, 90)
    assert st == "EXTENDED — WAIT" and act == "HOLD" and sz == "Wait Pullback"

    # 3. Target 1 Hit -> BOOK PROFIT
    st, act, _ = evaluate_live_status_and_action("Golden cross", 85.0, 3.0, 100.0, 122.0, 103.0, 120.0, 89.0, 10.0, 2.0, 20, 90)
    assert st == "TARGET 1 HIT — TRAIL" and act == "BOOK PROFIT"

    # 4. Stop Hit -> SELL
    st, act, _ = evaluate_live_status_and_action("Golden cross", 85.0, 3.0, 100.0, 88.0, 103.0, 120.0, 89.0, 10.0, 2.0, 5, 90)
    assert st == "STOP HIT" and act == "SELL"

    # 5. Time Stop when flat -> SELL
    st, act, _ = evaluate_live_status_and_action("Golden cross", 70.0, 1.0, 100.0, 100.5, 103.0, 120.0, 89.0, 10.0, 2.0, 95, 90)
    assert st == "TIME STOP" and act == "SELL"

    # 6. Stretched above 20 EMA: ultra-strong stays STRONG BUY (STRETCHED — BUY); marginal drops to HOLD
    st, act, sz = evaluate_live_status_and_action("Steady Accumulation", 88.0, 4.0, 100.0, 101.0, 103.0, 135.0, 85.0, 15.0, 2.3, 1, 180, is_stretched=True)
    assert st == "STRETCHED — BUY" and act == "STRONG BUY" and sz == "Half (Stretched)"
    st, act, sz = evaluate_live_status_and_action("Steady Accumulation", 58.0, 0.2, 100.0, 101.0, 103.0, 135.0, 85.0, 15.0, 2.3, 1, 180, is_stretched=True)
    assert st == "STRETCHED — WAIT BASE" and act == "HOLD" and sz == "Wait Base"


def test_ordered_sequence_features():
    sr_df = pd.DataFrame([
        {"Symbol": "SEQ1", "Signal_Type": "Early Accumulation", "Signal_date": "2026-01-01", "ret_1m": 5.0, "ret_3m": 12.0, "ret_6m": 25.0},
        {"Symbol": "SEQ1", "Signal_Type": "Steady Accumulation", "Signal_date": "2026-01-15", "ret_1m": None, "ret_3m": None, "ret_6m": None},
        {"Symbol": "SEQ2", "Signal_Type": "Golden cross", "Signal_date": "2026-01-01", "ret_1m": 2.0, "ret_3m": 4.0, "ret_6m": 8.0},
        {"Symbol": "SEQ2", "Signal_Type": "Golden cross", "Signal_date": "2026-01-15", "ret_1m": None, "ret_3m": None, "ret_6m": None},
    ])
    lookup = _build_symbol_history_lookup(sr_df)
    h1 = get_symbol_matured_history(lookup, "SEQ1", "2026-01-15", "Steady Accumulation", 30)
    assert h1["is_early_to_steady_30d"] == 1
    assert h1["is_golden_repeat_30d"] == 0
    h2 = get_symbol_matured_history(lookup, "SEQ2", "2026-01-15", "Golden cross", 30)
    assert h2["is_golden_repeat_30d"] == 1


def test_generate_recommendations_12m_and_fallback(tmp_path):
    db_path = _create_mock_db(tmp_path)
    rec_df = generate_recommendations(db_path, lookback_days=365)

    # OLD (2025-01-05) is >365 days before 2026-12-10, PENNY (< Rs.10) must be excluded
    assert "OLD" not in set(rec_df["Symbol"])
    assert "PENNY" not in set(rec_df["Symbol"])
    assert set(rec_df["Symbol"]) == {"AAA", "BBB", "CCC"}
    assert rec_df["Symbol"].is_unique
    assert rec_df[rec_df["Symbol"] == "AAA"].iloc[0]["Signal_Type"] == "Steady Accumulation"
    assert rec_df["Confidence_Score"].max() <= 98.0

    # BBB had no STOCK_PRICES row -> should fall back to SIGNAL_RETURNS.current_price (203.0)
    bbb = rec_df[rec_df["Symbol"] == "BBB"].iloc[0]
    assert bbb["Current_Price"] == 203.0

    # CCC is at 125 vs Signal_Price 100 -> Target 1 Hit or Extended
    ccc = rec_df[rec_df["Symbol"] == "CCC"].iloc[0]
    assert ccc["Target1_Price"] > ccc["Signal_Price"] > ccc["Stop_Loss_Price"]
    assert ccc["Best_Horizon"] in {"1M", "3M", "6M"}
    assert "Score_6M" in rec_df.columns and "Score_2W" not in rec_df.columns


def test_simulate_daily_exits():
    # Case 1: Immediate stop-out at -10% on Day 2, even though Day 10 rallies
    res1 = simulate_daily_exits(np.array([95.0, 89.0, 110.0, 125.0]), 100.0, cost_pct=0.40)
    assert res1["sim_trail10_ret"] == -10.40
    assert res1["sim_trail10_days"] == 2
    assert res1["sim_2stage_ret"] == -10.40

    # Case 2: Rallies to 140 (+40%), then pulls back to 124 (<= 140 * 0.90 = 126) -> Trail-10 exits at +26% - 0.40% = +25.6%
    res2 = simulate_daily_exits(
        np.array([105.0, 120.0, 140.0, 124.0]),
        100.0,
        ema20_series=np.array([102.0, 110.0, 125.0, 126.0]),
        cost_pct=0.40,
    )
    assert res2["sim_trail10_ret"] == 25.60
    assert res2["sim_2stage_ret"] == 23.20  # 0.4*20 + 0.6*26 - 0.40 = 23.20
    assert res2["sim_ema20_ret"] == 23.60   # Day 4 close 124 < ema 126 -> 24 - 0.40 = 23.60


def test_wilder_rsi_correctness():
    # Strictly rising series -> avg_loss == 0 & avg_gain > 0 -> 100.0 (not 50.0!)
    up = pd.Series(np.linspace(100.0, 140.0, 30))
    rsi_up = calculate_rsi(up, period=14)
    assert round(float(rsi_up.iloc[-1]), 2) == 100.0

    # Strictly falling series -> 0.0
    dn = pd.Series(np.linspace(140.0, 100.0, 30))
    rsi_dn = calculate_rsi(dn, period=14)
    assert round(float(rsi_dn.iloc[-1]), 2) == 0.0

    # Flat series -> 50.0
    flat = pd.Series([100.0] * 30)
    rsi_flat = calculate_rsi(flat, period=14)
    assert round(float(rsi_flat.iloc[-1]), 2) == 50.0


def test_parin_broken_trend_and_below_entry_gates():
    # 1. Broken trend (below live 50/200 EMA & negative return) -> BROKEN TREND / SELL
    st, act, _ = evaluate_live_status_and_action(
        "Steady Accumulation", 85.0, 4.0, 723.4, 646.35, 759.57, 976.59, 614.89,
        15.0, 2.33, 139, 180, entry_zone_low=706.68, live_broken_trend=True,
        pct_from_52wh=-18.0, pct_above_ema20=-1.5,
    )
    assert st == "BROKEN TREND" and act == "SELL"

    # 2. Below entry zone low (not broken trend yet): high-score -> PULLBACK — BUY; marginal -> HOLD
    st, act, _ = evaluate_live_status_and_action(
        "Steady Accumulation", 85.0, 4.0, 723.4, 690.0, 759.57, 976.59, 614.89,
        15.0, 2.33, 10, 180, entry_zone_low=706.68, live_broken_trend=False,
        pct_from_52wh=-12.0, pct_above_ema20=-1.0,
    )
    assert st == "PULLBACK — BUY" and act == "STRONG BUY"
    st, act, _ = evaluate_live_status_and_action(
        "Steady Accumulation", 55.0, 0.2, 723.4, 690.0, 759.57, 976.59, 614.89,
        15.0, 2.33, 10, 180, entry_zone_low=706.68, live_broken_trend=False,
        pct_from_52wh=-12.0, pct_above_ema20=-1.0,
    )
    assert st == "BELOW ENTRY — WEAK" and act == "HOLD"

    # 3. Weak RS (>35% off 52W High): high-score -> WEAK RS — BUY; marginal -> HOLD
    st, act, _ = evaluate_live_status_and_action(
        "Steady Accumulation", 85.0, 4.0, 100.0, 101.0, 103.0, 135.0, 85.0,
        15.0, 2.33, 5, 180, entry_zone_low=98.0, live_broken_trend=False,
        pct_from_52wh=-40.0, pct_above_ema20=1.0,
    )
    assert st == "WEAK RS — BUY" and act == "STRONG BUY"
    st, act, _ = evaluate_live_status_and_action(
        "Steady Accumulation", 55.0, 0.2, 100.0, 101.0, 103.0, 135.0, 85.0,
        15.0, 2.33, 5, 180, entry_zone_low=98.0, live_broken_trend=False,
        pct_from_52wh=-40.0, pct_above_ema20=1.0,
    )
    assert st == "WEAK RS — LAGGARD" and act == "HOLD"

    # 4. Smooth freshness decay penalizes 139d vs 5d without hard-dropping
    assert _compute_freshness_adj(5, "6M") > _compute_freshness_adj(139, "6M")
    assert _compute_freshness_adj(139, "6M") > _compute_freshness_adj(139, "1M")


def test_upsert_signal_returns_percent_scale(tmp_path):
    db_path = str(tmp_path / "upsert_pct.db")
    conn = sqlite3.connect(db_path)
    pd.DataFrame([
        {
            "Symbol": "ETERNAL",
            "Signal_Type": "Death cross",
            "Signal_date": "2026-02-24",
            "Signal_Price": 254.0,
            "Updated_Signal_Price": 254.0,
            "Signal_Rank": 1,
            "current_price": 300.0,
            "current_date": "2026-06-01",
            "ret_sinceSignal": 18.11,
            "ret_sinceSignal_perc": "18%",
        }
    ]).to_sql("SIGNAL_RETURNS", conn, index=False)
    pd.DataFrame([
        {"SYMBOL": "ETERNAL", "Close": 408.60, "Date": "2026-12-15"}
    ]).to_sql("STOCK_PRICES", conn, index=False)

    out = _upsert_signal_returns(conn, pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    conn.close()
    assert len(out) == 1
    assert round(float(out.iloc[0]["ret_sinceSignal"]), 2) == 60.87
    assert out.iloc[0]["ret_sinceSignal_perc"] == "61%"


def test_sector_pulse_nudge_and_feature_cols_unchanged(tmp_path):
    # ML feature vector must remain untouched (25 features, no sector features inside ML model)
    assert len(FEATURE_COLS) == 25
    assert not any("sec" in c.lower() for c in FEATURE_COLS)

    db_path = _create_mock_db(tmp_path)
    conn = sqlite3.connect(db_path)

    # Replace STOCK_DETAILS with 3 identical candidates mapped to different Sector Pulse verdicts
    pd.DataFrame([
        {"SYMBOL": "SWEET", "COMPANY_NAME": "Sweet Ltd", "EXCHANGE": "NSE", "UPDATE_DATE": "2026-12-11", "PULSE_INDEX": "Nifty IT"},
        {"SYMBOL": "LEAN", "COMPANY_NAME": "Lean Ltd", "EXCHANGE": "NSE", "UPDATE_DATE": "2026-12-11", "PULSE_INDEX": "Nifty Pharma"},
        {"SYMBOL": "AVOID", "COMPANY_NAME": "Avoid Ltd", "EXCHANGE": "NSE", "UPDATE_DATE": "2026-12-11", "PULSE_INDEX": "Nifty Realty"},
    ]).to_sql("STOCK_DETAILS", conn, if_exists="replace", index=False)

    pd.DataFrame([
        {"SYMBOL": "SWEET", "Close": 101.0, "Date": "2026-12-11"},
        {"SYMBOL": "LEAN", "Close": 101.0, "Date": "2026-12-11"},
        {"SYMBOL": "AVOID", "Close": 101.0, "Date": "2026-12-11"},
    ]).to_sql("STOCK_PRICES", conn, if_exists="replace", index=False)

    pd.DataFrame([
        {"Symbol": "SWEET", "Date": "2026-12-10", "Close": 100.0, "RSI": 60.0, "AD_Slope": 0.08, "Avg_Volume_Spike": 1.3, "Accum_Score": 75.0, "Signal_Stage": "Steady Accumulation"},
        {"Symbol": "LEAN", "Date": "2026-12-10", "Close": 100.0, "RSI": 60.0, "AD_Slope": 0.08, "Avg_Volume_Spike": 1.3, "Accum_Score": 75.0, "Signal_Stage": "Steady Accumulation"},
        {"Symbol": "AVOID", "Date": "2026-12-10", "Close": 100.0, "RSI": 60.0, "AD_Slope": 0.08, "Avg_Volume_Spike": 1.3, "Accum_Score": 75.0, "Signal_Stage": "Steady Accumulation"},
    ]).to_sql("SIGNAL_ACCUMULATION_STEADY", conn, if_exists="replace", index=False)

    pd.DataFrame([
        {"Index_Name": "Nifty IT", "Category": "SECTOR", "Verdict": "Lean In", "RS_3M_Vs_Nifty500": 2.5},
        {"Index_Name": "Nifty Pharma", "Category": "SECTOR", "Verdict": "Lean In", "RS_3M_Vs_Nifty500": 12.0},
        {"Index_Name": "Nifty Realty", "Category": "SECTOR", "Verdict": "Avoid", "RS_3M_Vs_Nifty500": -4.0},
    ]).to_sql("MARKET_PULSE", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()

    rec_df = generate_recommendations(db_path).set_index("Symbol")
    assert rec_df.loc["SWEET", "Confidence_Score"] > rec_df.loc["LEAN", "Confidence_Score"]
    assert rec_df.loc["LEAN", "Confidence_Score"] > rec_df.loc["AVOID", "Confidence_Score"]
    assert "Sector: Nifty IT Lean In (+6)" in rec_df.loc["SWEET", "Rationale"]
    assert "Sector: Nifty Pharma Lean In (+4)" in rec_df.loc["LEAN", "Rationale"]
    assert "Sector: Nifty Realty Avoid (-6)" in rec_df.loc["AVOID", "Rationale"]


def test_holistic_stretch_8pct_and_6m_sl12(tmp_path):
    from src.recommendation_engine import HORIZON_CONFIG

    cfg6 = HORIZON_CONFIG["6M"]
    assert cfg6["sl_pct"] == 12.0
    assert cfg6["sl_min"] == 10.0 and cfg6["sl_max"] == 14.0

    db_path = _create_mock_db(tmp_path)
    conn = sqlite3.connect(db_path)
    pd.DataFrame([
        {"SYMBOL": "IN8", "COMPANY_NAME": "In8 Ltd", "EXCHANGE": "NSE", "UPDATE_DATE": "2026-12-11"},
        {"SYMBOL": "ST9", "COMPANY_NAME": "St9 Ltd", "EXCHANGE": "NSE", "UPDATE_DATE": "2026-12-11"},
        {"SYMBOL": "ST25", "COMPANY_NAME": "St25 Ltd", "EXCHANGE": "NSE", "UPDATE_DATE": "2026-12-11"},
    ]).to_sql("STOCK_DETAILS", conn, if_exists="replace", index=False)
    # 20ema = 100.0 -> IN8 close 107.5 (+7.5% <= +8%), ST9 close 109.0 (+9.0%), ST25 close 125.0 (+25.0%)
    pd.DataFrame([
        {"SYMBOL": "IN8", "Close": 107.5, "20ema": 100.0, "Date": "2026-12-11"},
        {"SYMBOL": "ST9", "Close": 109.0, "20ema": 100.0, "Date": "2026-12-11"},
        {"SYMBOL": "ST25", "Close": 125.0, "20ema": 100.0, "Date": "2026-12-11"},
    ]).to_sql("STOCK_PRICES", conn, if_exists="replace", index=False)
    pd.DataFrame([
        {"Symbol": "IN8", "Date": "2026-12-10", "Close": 105.0, "RSI": 60.0, "AD_Slope": 0.08, "Avg_Volume_Spike": 1.3, "Accum_Score": 80.0, "Signal_Stage": "Steady Accumulation"},
        {"Symbol": "ST9", "Date": "2026-12-10", "Close": 105.0, "RSI": 60.0, "AD_Slope": 0.08, "Avg_Volume_Spike": 1.3, "Accum_Score": 80.0, "Signal_Stage": "Steady Accumulation"},
        {"Symbol": "ST25", "Date": "2026-12-10", "Close": 105.0, "RSI": 60.0, "AD_Slope": 0.08, "Avg_Volume_Spike": 1.3, "Accum_Score": 80.0, "Signal_Stage": "Steady Accumulation"},
    ]).to_sql("SIGNAL_ACCUMULATION_STEADY", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()

    rec_df = generate_recommendations(db_path).set_index("Symbol")
    assert rec_df.loc["IN8", "Pct_Above_EMA20"] == 7.5
    assert rec_df.loc["ST9", "Pct_Above_EMA20"] == 9.0
    assert rec_df.loc["ST25", "Pct_Above_EMA20"] == 25.0
    # Soft stretch penalty strictly lowers Expected_Net_Return_Pct and Confidence_Score for stretched twins
    assert rec_df.loc["IN8", "Expected_Net_Return_Pct"] > rec_df.loc["ST9", "Expected_Net_Return_Pct"]
    assert rec_df.loc["ST9", "Expected_Net_Return_Pct"] > rec_df.loc["ST25", "Expected_Net_Return_Pct"]
    assert rec_df.loc["IN8", "Confidence_Score"] > rec_df.loc["ST9", "Confidence_Score"]
    assert "Stretched -" in rec_df.loc["ST9", "Rationale"]
    assert "Stretched -" in rec_df.loc["ST25", "Rationale"]
    assert "Stretched -" not in rec_df.loc["IN8", "Rationale"]


def test_signal_returns_ignores_nan_close_and_heals_from_stock_prices(tmp_path):
    from src.signal_returns import merge_signals_with_prices, updated_signal_price, calculate_returns

    signals_df = pd.DataFrame([{
        "Symbol": "PRIVISCL",
        "Signal_date": "2026-12-18",
        "Signal_Type": "Steady Accumulation",
        "Signal_Price": 3983.3,
        "Signal_Rank": 1,
    }])
    stock_df = pd.DataFrame([
        {"Symbol": "PRIVISCL", "Date": "2026-12-18", "Close": 3983.3, "20ema": 3800.0},
        {"Symbol": "PRIVISCL", "Date": "2026-12-21", "Close": np.nan, "20ema": np.nan},
    ])
    merged = merge_signals_with_prices(signals_df, stock_df)
    usp = updated_signal_price(merged, stock_df)
    ret_df = calculate_returns(usp)
    assert len(ret_df) == 1
    assert pd.notna(ret_df.iloc[0]["current_price"])
    assert round(float(ret_df.iloc[0]["current_price"]), 2) == 3983.3

    # Verify _upsert_signal_returns heals a refreshed row whose current_price is None or older than STOCK_PRICES
    db_path = str(tmp_path / "heal.db")
    conn = sqlite3.connect(db_path)
    pd.DataFrame([
        {"SYMBOL": "PRIVISCL", "Close": 4181.0, "Date": "2026-12-21"}
    ]).to_sql("STOCK_PRICES", conn, index=False)

    stale_returns = pd.DataFrame([{
        "Symbol": "PRIVISCL",
        "Signal_Type": "Steady Accumulation",
        "Signal_date": "2026-12-18",
        "Signal_Price": 3983.3,
        "Updated_Signal_Price": 3983.3,
        "Signal_Rank": 1,
        "current_price": None,
        "current_date": "2026-12-18",
        "ret_sinceSignal": None,
        "ret_sinceSignal_perc": None,
    }])
    healed = _upsert_signal_returns(conn, pd.DataFrame(), stale_returns, pd.DataFrame())
    conn.close()
    assert len(healed) == 1
    assert round(float(healed.iloc[0]["current_price"]), 2) == 4181.0
    assert str(healed.iloc[0]["current_date"])[:10] == "2026-12-21"
    assert round(float(healed.iloc[0]["ret_sinceSignal"]), 2) == 4.96
    assert healed.iloc[0]["ret_sinceSignal_perc"] == "5%"


def test_generate_signal_returns_skips_matured_and_updates_since_signal_extremes(tmp_path):
    from src.signal_returns import generate_signal_returns

    db_path = str(tmp_path / "skip_matured.db")
    conn = sqlite3.connect(db_path)

    pd.DataFrame([
        {"Symbol": "OLDCO", "Date": "2023-06-01", "Close": 100.0, "AD_Slope": 0.1, "Avg_Volume_Spike": 1.5, "Signal_Stage": "Steady Accumulation"},
        {"Symbol": "NEWCO", "Date": "2026-12-10", "Close": 200.0, "AD_Slope": 0.1, "Avg_Volume_Spike": 1.6, "Signal_Stage": "Steady Accumulation"},
    ]).to_sql("SIGNAL_ACCUMULATION_STEADY", conn, index=False)

    pd.DataFrame(columns=["Symbol", "date_2", "signal_2", "Price_2", "upFrom52wlow", "Vol2", "Date_1", "Vol1"]).to_sql(
        "SIGNAL_EMA_CROSS", conn, index=False
    )

    # STOCK_PRICES: OLDCO hits a new high (250.0 vs prior max 180.0); NEWCO is at 210.0
    pd.DataFrame([
        {"SYMBOL": "OLDCO", "Close": 250.0, "Date": "2026-12-22", "UPDATE_DATE": "2026-12-22"},
        {"SYMBOL": "NEWCO", "Close": 210.0, "Date": "2026-12-22", "UPDATE_DATE": "2026-12-22"},
    ]).to_sql("STOCK_PRICES", conn, index=False)

    # Pre-populate matured 2023 signal in SIGNAL_RETURNS
    pd.DataFrame([{
        "Symbol": "OLDCO",
        "Signal_Type": "Steady Accumulation",
        "Signal_date": "2023-06-01",
        "Signal_Price": 100.0,
        "Updated_Signal_Price": 100.0,
        "Signal_Rank": 1,
        "ret_1m": 12.5,
        "ret_1y": 45.0,
        "ret_sinceSignal": 80.0,
        "ret_sinceSignal_perc": "80%",
        "ret_sinceSignal_max": 80.0,
        "ret_sinceSignal_max_price": 180.0,
        "ret_sinceSignal_max_date": "2026-06-01",
        "ret_sinceSignal_dd": -10.0,
        "ret_sinceSignal_dd_price": 90.0,
        "ret_sinceSignal_dd_date": "2023-07-01",
        "current_price": 180.0,
        "current_date": "2026-12-18",
    }]).to_sql("SIGNAL_RETURNS", conn, index=False)
    conn.commit()
    conn.close()

    # stock_df only covers Dec 2026 (OLDCO 2023-06-01 < stock_df_min_date)
    stock_df = pd.DataFrame([
        {"Symbol": "NEWCO", "Date": "2026-12-10", "Close": 200.0, "20ema": 195.0},
        {"Symbol": "NEWCO", "Date": "2026-12-22", "Close": 210.0, "20ema": 200.0},
        {"Symbol": "OLDCO", "Date": "2026-12-10", "Close": 220.0, "20ema": 210.0},
        {"Symbol": "OLDCO", "Date": "2026-12-22", "Close": 250.0, "20ema": 230.0},
    ])

    ok, out = generate_signal_returns(db_path, stock_df)
    assert ok is True
    out = out.set_index("Symbol")

    # Matured OLDCO keeps locked ret_1m/ret_1y, updates current_price & new max
    assert out.loc["OLDCO", "ret_1m"] == 12.5
    assert out.loc["OLDCO", "ret_1y"] == 45.0
    assert out.loc["OLDCO", "current_price"] == 250.0
    assert out.loc["OLDCO", "ret_sinceSignal"] == 150.0
    assert out.loc["OLDCO", "ret_sinceSignal_max"] == 150.0
    assert out.loc["OLDCO", "ret_sinceSignal_max_price"] == 250.0
    assert str(out.loc["OLDCO", "ret_sinceSignal_max_date"])[:10] == "2026-12-22"
    assert out.loc["OLDCO", "ret_sinceSignal_dd_price"] == 90.0  # unchanged

    # Active NEWCO is computed normally
    assert out.loc["NEWCO", "current_price"] == 210.0
    assert out.loc["NEWCO", "ret_sinceSignal"] == 5.0
