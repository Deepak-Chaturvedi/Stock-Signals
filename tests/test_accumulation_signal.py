import os
import sys
import numpy as np
import pandas as pd

# Ensure the src package is on the import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from accumulation_signal import detect_gradual_accumulation, filter_accumulation


def _make_price_series(n_days=100, start_price=100.0, daily_drift=0.0012, spike_only_last_day=False):
    dates = pd.date_range("2026-01-01", periods=n_days, freq="B")
    rng = np.random.default_rng(42)
    closes = [start_price]
    for i in range(1, n_days):
        if spike_only_last_day:
            # Flat/slightly down until the very last day
            chg = -0.002 if i < n_days - 1 else 0.08
        else:
            chg = daily_drift + rng.normal(0, 0.007)
        closes.append(closes[-1] * (1 + chg))

    closes = np.array(closes)
    if spike_only_last_day:
        highs = closes * 1.005
        lows = closes * 0.995
        volumes = np.full(n_days, 10000.0)
        volumes[-1] = 200000.0
    else:
        # Close near daily high -> positive CLV (institutional accumulation)
        highs = closes * 1.002
        lows = closes * 0.990
        volumes = np.where(np.diff(closes, prepend=closes[0]) > 0, 25000.0, 12000.0)

    df = pd.DataFrame({
        "Symbol": ["TEST"] * n_days,
        "Date": dates,
        "Close": closes,
        "High": highs,
        "Low": lows,
        "Volume": volumes,
    })
    df["20ema"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["50ema"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["200ema"] = df["Close"].ewm(span=200, adjust=False).mean()
    df["7dv"] = df["Volume"].rolling(7).mean().fillna(10000.0)
    df["30dv"] = df["Volume"].rolling(30).mean().fillna(10000.0)
    return df


def test_detect_returns_empty_without_error():
    df = pd.DataFrame({
        "Symbol": ["AAA"],
        "Date": ["2020-01-01"],
        "Close": [1],
        "High": [1],
        "Low": [1],
        "Volume": [1],
        "20ema": [2],
        "50ema": [3],
        "200ema": [4],
        "7dv": [0],
        "30dv": [0]
    })
    result = detect_gradual_accumulation(df, ad_window=5)
    assert result.empty


def test_steady_accumulation_detected_and_filtered():
    df = _make_price_series(n_days=100, daily_drift=0.003, spike_only_last_day=False)
    res = detect_gradual_accumulation(df)
    assert not res.empty
    assert res.iloc[0]["Accumulating"] is True or res.iloc[0]["Accumulating"] == True
    assert res.iloc[0]["CMF_30"] > 0
    assert res.iloc[0]["AD_Consistency"] >= 0.55
    filtered = filter_accumulation(res)
    assert len(filtered) == 1


def test_one_time_spike_rejected():
    df = _make_price_series(n_days=100, spike_only_last_day=True)
    res = detect_gradual_accumulation(df)
    assert not res.empty
    filtered = filter_accumulation(res)
    assert filtered.empty


def test_detect_gradual_accumulation_ignores_trailing_nan_close():
    df = _make_price_series(n_days=100, daily_drift=0.003, spike_only_last_day=False)
    phantom = df.iloc[[-1]].copy()
    phantom["Date"] = phantom["Date"] + pd.Timedelta(days=1)
    phantom["Close"] = np.nan
    df_with_nan = pd.concat([df, phantom], ignore_index=True)

    res = detect_gradual_accumulation(df_with_nan)
    assert not res.empty
    assert pd.notna(res.iloc[0]["Close"])
    assert res.iloc[0]["Close"] == float(df.iloc[-1]["Close"])
    assert res.iloc[0]["Date"] == df.iloc[-1]["Date"]
