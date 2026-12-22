# src/accumulation_signal.py

import pandas as pd
import numpy as np
import sqlite3


def calculate_ad_line(df):
    """Calculate Accumulation/Distribution Line (cumulative)."""
    hl_diff = (df['High'] - df['Low']).replace(0, np.nan)
    mf_multiplier = ((2 * df['Close'] - df['High'] - df['Low']) / hl_diff).fillna(0).clip(-1.0, 1.0)
    mf_volume = mf_multiplier * df['Volume']
    return mf_volume.cumsum()


def calculate_rsi(close, period=14):
    """Calculate TradingView-compatible Wilder's RSI (RMA smoothing)."""
    delta = pd.to_numeric(close, errors="coerce").diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Handle flat/all-up edge cases cleanly: avg_loss==0 & avg_gain>0 -> 100.0; both 0 -> 50.0
    rsi = np.where((avg_loss == 0.0) & (avg_gain > 0.0), 100.0, rsi)
    rsi = np.where((avg_loss == 0.0) & (avg_gain == 0.0), 50.0, rsi)
    return pd.Series(rsi, index=close.index).fillna(50.0)


def _rolling_slope_normalized(series, window):
    """Fast vectorized linear slope normalized by mean absolute value."""
    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    x_var = ((x - x_mean) ** 2).sum()
    if x_var == 0:
        return pd.Series(0.0, index=series.index)
    # Use rolling dot product via numpy stride or simple cov
    y_mean = series.rolling(window).mean()
    # Weighted sum: sum((x - x_mean) * y) / x_var
    weights = x - x_mean
    cov = series.rolling(window).apply(lambda y: np.dot(weights, y) / x_var, raw=True)
    return cov


def detect_gradual_accumulation(df_all,
                                 ad_window=20,
                                 slope_threshold=0.0,
                                 price_ma_ratio=0.7,
                                 rsi_threshold=50,
                                 volume_spike_threshold=2.5):
    """
    Detect steady multi-period institutional accumulation across 14d, 30d, 60d, and 90d rolling windows.
    Filters out one-time volume spikes by requiring consistent Chaikin Money Flow (CMF),
    A/D line consistency, Up/Down volume absorption, and Stage 2 trend alignment.
    """
    if df_all is None or df_all.empty:
        return pd.DataFrame()

    df_all = df_all.copy()
    df_all['Date'] = pd.to_datetime(df_all['Date'])
    results = []

    min_rows = max(ad_window + 10, 35)

    for symbol, df in df_all.groupby('Symbol'):
        df = df.copy()
        df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
        df = df[df['Close'].notna() & (df['Close'] > 0)].sort_values('Date')

        if len(df) < min_rows:
            continue

        # 1. Close Location Value (CLV) & Money Flow Volume
        hl_diff = (df['High'] - df['Low']).replace(0, np.nan)
        clv = ((2 * df['Close'] - df['High'] - df['Low']) / hl_diff).fillna(0.0).clip(-1.0, 1.0)
        mf_vol = clv * df['Volume']
        df['ad_line'] = mf_vol.cumsum()

        # 2. Multi-horizon Chaikin Money Flow (CMF: 14d, 30d, 60d, 90d)
        cmf_14 = (mf_vol.rolling(14, min_periods=10).sum() / df['Volume'].rolling(14, min_periods=10).sum().replace(0, np.nan)).fillna(0.0)
        cmf_30 = (mf_vol.rolling(30, min_periods=20).sum() / df['Volume'].rolling(30, min_periods=20).sum().replace(0, np.nan)).fillna(0.0)
        cmf_60 = (mf_vol.rolling(60, min_periods=30).sum() / df['Volume'].rolling(60, min_periods=30).sum().replace(0, np.nan)).fillna(0.0)
        cmf_90 = (mf_vol.rolling(90, min_periods=45).sum() / df['Volume'].rolling(90, min_periods=45).sum().replace(0, np.nan)).fillna(0.0)

        # 3. A/D Consistency: % of 5-day rolling blocks in past 60d (steady) and 25d (early) with positive net A/D
        ad_5d_chg = df['ad_line'].diff(5)
        ad_consistency = (ad_5d_chg > 0).astype(float).rolling(60, min_periods=20).mean().fillna(0.0)
        ad_consistency_25 = (ad_5d_chg > 0).astype(float).rolling(25, min_periods=14).mean().fillna(0.0)

        # 4. Up/Down Volume Ratio (20-day)
        price_diff = df['Close'].diff()
        up_vol = df['Volume'].where(price_diff > 0, 0.0).rolling(ad_window, min_periods=10).sum()
        down_vol = df['Volume'].where(price_diff < 0, 0.0).rolling(ad_window, min_periods=10).sum().replace(0, np.nan)
        ud_ratio = (up_vol / down_vol).fillna(1.0).clip(0.0, 10.0)

        # 5. Trend & EMA adherence
        df['above_ema'] = df['Close'] > df['20ema']
        df['percent_above_ema'] = df['above_ema'].rolling(ad_window, min_periods=10).mean().fillna(0.0)
        above_ema_14 = df['above_ema'].rolling(14, min_periods=10).mean().fillna(0.0)

        # 6. Volume Spike check (reject single-day blow-off spikes)
        df['avg_volume'] = df['Volume'].rolling(ad_window, min_periods=10).mean()
        df['volume_spike_ratio'] = (df['Volume'] / df['avg_volume'].replace(0, np.nan)).fillna(1.0)
        df['avg_spike'] = df['volume_spike_ratio'].rolling(ad_window, min_periods=10).mean().fillna(1.0)

        # 7. Volatility Contraction (ATR 10 <= ATR 30) & Tightness from 20d High
        tr1 = df['High'] - df['Low']
        tr2 = (df['High'] - df['Close'].shift(1)).abs()
        tr3 = (df['Low'] - df['Close'].shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr_10 = tr.rolling(10, min_periods=5).mean()
        atr_30 = tr.rolling(30, min_periods=15).mean()
        vol_contracting = (atr_10 <= atr_30 * 1.05).fillna(False)

        high_20 = df['High'].rolling(20, min_periods=10).max()
        pct_from_20d_high = ((high_20 - df['Close']) / high_20.replace(0, np.nan)).fillna(1.0)

        # 8. RSI
        df['rsi'] = calculate_rsi(df['Close'])

        # 9. Steady vs Early Accumulation Conditions
        steady_flow = (cmf_30 >= 0.04) & (cmf_60 >= 0.02) & (ad_consistency >= 0.55) & (ud_ratio >= 1.10)
        price_ok = (df['percent_above_ema'] >= price_ma_ratio) & (pct_from_20d_high <= 0.10)
        momentum_ok = (df['rsi'] >= rsi_threshold) & (df['rsi'] <= 75) & (df['avg_spike'] <= volume_spike_threshold)

        steady_accum = steady_flow & price_ok & momentum_ok

        early_flow = (cmf_14 >= 0.05) & (cmf_30 >= 0.02) & (ad_consistency_25 >= 0.55) & (ud_ratio >= 1.10)
        early_entry_ok = (above_ema_14 >= 0.65) & (pct_from_20d_high <= 0.10) & (df['Close'] <= df['50ema'] * 1.15)
        early_accum = early_flow & early_entry_ok & momentum_ok

        df['accumulating'] = steady_accum | early_accum

        # 10. Composite Accumulation Quality Score (0-100)
        cmf_pts = np.clip((cmf_30 - 0.04) / 0.20 * 30, 0, 30)
        consistency_pts = np.clip((ad_consistency - 0.50) / 0.40 * 25, 0, 25)
        ud_pts = np.clip((ud_ratio - 1.10) / 1.40 * 20, 0, 20)
        trend_pts = np.clip(df['percent_above_ema'] * 10 + vol_contracting.astype(float) * 5, 0, 15)
        rsi_pts = np.clip((1 - (df['rsi'] - 60).abs() / 15) * 10, 0, 10)
        accum_score = (cmf_pts + consistency_pts + ud_pts + trend_pts + rsi_pts).round(1)

        latest = df.iloc[-1]
        is_steady = bool(steady_accum.iloc[-1])
        is_early = bool(early_accum.iloc[-1])
        signal_stage = 'Steady Accumulation' if is_steady else ('Early Accumulation' if is_early else None)

        results.append({
            'Symbol': symbol,
            'Date': latest['Date'],
            'AD_Slope': round(float(cmf_30.iloc[-1]), 4),  # Normalized CMF_30 for compatibility
            'Above_20EMA_%': round(float(latest['percent_above_ema']) * 100, 1),
            'Avg_Volume_Spike': round(float(latest['avg_spike']), 2),
            'RSI': round(float(latest['rsi']), 2),
            'Accumulating': bool(latest['accumulating']),
            'Signal_Stage': signal_stage,
            '20ema': float(latest['20ema']),
            '50ema': float(latest['50ema']),
            '200ema': float(latest['200ema']),
            'Close': float(latest['Close']),
            '7dv': float(latest['7dv']),
            '30dv': float(latest['30dv']),
            'CMF_14': round(float(cmf_14.iloc[-1]), 4),
            'CMF_30': round(float(cmf_30.iloc[-1]), 4),
            'CMF_60': round(float(cmf_60.iloc[-1]), 4),
            'CMF_90': round(float(cmf_90.iloc[-1]), 4),
            'UD_Ratio_20': round(float(ud_ratio.iloc[-1]), 2),
            'AD_Consistency': round(float(ad_consistency.iloc[-1]), 2),
            'Volatility_Contraction': bool(vol_contracting.iloc[-1]),
            'Accum_Score': float(accum_score.iloc[-1]),
        })

    result_df = pd.DataFrame(results)
    if result_df.empty:
        return result_df
    return result_df.sort_values(by=['Accumulating', 'Accum_Score'], ascending=[False, False]).reset_index(drop=True)


def detect_gradual_accumulation_historical(
    df_all,
    start_date="2022-01-01",
    ad_window=20,
    price_ma_ratio=0.75,
    rsi_threshold=50,
    volume_spike_threshold=2.5,
    cooldown_days=20,
):
    """
    Vectorized historical scan of steady and early accumulation signals from `start_date` onwards.
    Uses the exact same indicator & scoring logic as `detect_gradual_accumulation`, enforcing
    a `cooldown_days` gap per Symbol so signals match live daily runs.
    """
    if df_all is None or df_all.empty:
        return pd.DataFrame()

    df_all = df_all.copy()
    df_all['Date'] = pd.to_datetime(df_all['Date'], errors='coerce')
    start_dt = pd.to_datetime(start_date)
    min_rows = max(ad_window + 10, 35)
    results = []

    for symbol, df in df_all.groupby('Symbol'):
        df = df.sort_values('Date').reset_index(drop=True)
        if len(df) < min_rows:
            continue

        hl_diff = (df['High'] - df['Low']).replace(0, np.nan)
        clv = ((2 * df['Close'] - df['High'] - df['Low']) / hl_diff).fillna(0.0).clip(-1.0, 1.0)
        mf_vol = clv * df['Volume']
        ad_line = mf_vol.cumsum()

        cmf_14 = (mf_vol.rolling(14, min_periods=10).sum() / df['Volume'].rolling(14, min_periods=10).sum().replace(0, np.nan)).fillna(0.0)
        cmf_30 = (mf_vol.rolling(30, min_periods=20).sum() / df['Volume'].rolling(30, min_periods=20).sum().replace(0, np.nan)).fillna(0.0)
        cmf_60 = (mf_vol.rolling(60, min_periods=30).sum() / df['Volume'].rolling(60, min_periods=30).sum().replace(0, np.nan)).fillna(0.0)
        cmf_90 = (mf_vol.rolling(90, min_periods=45).sum() / df['Volume'].rolling(90, min_periods=45).sum().replace(0, np.nan)).fillna(0.0)

        ad_5d_chg = ad_line.diff(5)
        ad_consistency = (ad_5d_chg > 0).astype(float).rolling(60, min_periods=20).mean().fillna(0.0)
        ad_consistency_25 = (ad_5d_chg > 0).astype(float).rolling(25, min_periods=14).mean().fillna(0.0)

        price_diff = df['Close'].diff()
        up_vol = df['Volume'].where(price_diff > 0, 0.0).rolling(ad_window, min_periods=10).sum()
        down_vol = df['Volume'].where(price_diff < 0, 0.0).rolling(ad_window, min_periods=10).sum().replace(0, np.nan)
        ud_ratio = (up_vol / down_vol).fillna(1.0).clip(0.0, 10.0)

        above_ema = df['Close'] > df['20ema']
        percent_above_ema = above_ema.rolling(ad_window, min_periods=10).mean().fillna(0.0)
        above_ema_14 = above_ema.rolling(14, min_periods=10).mean().fillna(0.0)

        avg_volume = df['Volume'].rolling(ad_window, min_periods=10).mean()
        volume_spike_ratio = (df['Volume'] / avg_volume.replace(0, np.nan)).fillna(1.0)
        avg_spike = volume_spike_ratio.rolling(ad_window, min_periods=10).mean().fillna(1.0)

        tr1 = df['High'] - df['Low']
        tr2 = (df['High'] - df['Close'].shift(1)).abs()
        tr3 = (df['Low'] - df['Close'].shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr_10 = tr.rolling(10, min_periods=5).mean()
        atr_30 = tr.rolling(30, min_periods=15).mean()
        vol_contracting = (atr_10 <= atr_30 * 1.05).fillna(False)

        high_20 = df['High'].rolling(20, min_periods=10).max()
        pct_from_20d_high = ((high_20 - df['Close']) / high_20.replace(0, np.nan)).fillna(1.0)

        rsi = calculate_rsi(df['Close'])

        steady_flow = (cmf_30 >= 0.04) & (cmf_60 >= 0.02) & (ad_consistency >= 0.55) & (ud_ratio >= 1.10)
        price_ok = (percent_above_ema >= price_ma_ratio) & (pct_from_20d_high <= 0.10)
        momentum_ok = (rsi >= rsi_threshold) & (rsi <= 75) & (avg_spike <= volume_spike_threshold)
        steady_accum = steady_flow & price_ok & momentum_ok

        early_flow = (cmf_14 >= 0.05) & (cmf_30 >= 0.02) & (ad_consistency_25 >= 0.55) & (ud_ratio >= 1.10)
        early_entry_ok = (above_ema_14 >= 0.65) & (pct_from_20d_high <= 0.10) & (df['Close'] <= df['50ema'] * 1.15)
        early_accum = early_flow & early_entry_ok & momentum_ok

        accumulating = steady_accum | early_accum

        cmf_pts = np.clip((cmf_30 - 0.04) / 0.20 * 30, 0, 30)
        consistency_pts = np.clip((ad_consistency - 0.50) / 0.40 * 25, 0, 25)
        ud_pts = np.clip((ud_ratio - 1.10) / 1.40 * 20, 0, 20)
        trend_pts = np.clip(percent_above_ema * 10 + vol_contracting.astype(float) * 5, 0, 15)
        rsi_pts = np.clip((1 - (rsi - 60).abs() / 15) * 10, 0, 10)
        accum_score = (cmf_pts + consistency_pts + ud_pts + trend_pts + rsi_pts).round(1)

        qual_idx = df.index[(df['Date'] >= start_dt) & accumulating].tolist()
        last_dt = None
        for idx in qual_idx:
            row = df.iloc[idx]
            dt_val = row['Date']
            if last_dt is not None and (dt_val - last_dt).days < cooldown_days:
                continue
            last_dt = dt_val
            is_steady = bool(steady_accum.iloc[idx])
            signal_stage = 'Steady Accumulation' if is_steady else 'Early Accumulation'
            results.append({
                'Symbol': symbol,
                'Date': dt_val,
                'AD_Slope': round(float(cmf_30.iloc[idx]), 4),
                'Above_20EMA_%': round(float(percent_above_ema.iloc[idx]) * 100, 1),
                'Avg_Volume_Spike': round(float(avg_spike.iloc[idx]), 2),
                'RSI': round(float(rsi.iloc[idx]), 2),
                'Accumulating': True,
                'Signal_Stage': signal_stage,
                '20ema': float(row['20ema']),
                '50ema': float(row['50ema']),
                '200ema': float(row['200ema']),
                'Close': float(row['Close']),
                '7dv': float(row['7dv']),
                '30dv': float(row['30dv']),
                'CMF_14': round(float(cmf_14.iloc[idx]), 4),
                'CMF_30': round(float(cmf_30.iloc[idx]), 4),
                'CMF_60': round(float(cmf_60.iloc[idx]), 4),
                'CMF_90': round(float(cmf_90.iloc[idx]), 4),
                'UD_Ratio_20': round(float(ud_ratio.iloc[idx]), 2),
                'AD_Consistency': round(float(ad_consistency.iloc[idx]), 2),
                'Volatility_Contraction': bool(vol_contracting.iloc[idx]),
                'Accum_Score': float(accum_score.iloc[idx]),
            })

    out = pd.DataFrame(results)
    if out.empty:
        return out
    return out.sort_values(by=['Date', 'Accum_Score'], ascending=[False, False]).reset_index(drop=True)


def filter_accumulation(accumulation_df):
    """Filter stocks that meet Stage 2 trend and steady accumulation criteria."""
    if accumulation_df is None or accumulation_df.empty:
        return pd.DataFrame() if accumulation_df is None else accumulation_df

    required_cols = ['20ema', '50ema', '200ema', 'Close', '7dv', '30dv', 'Accumulating']
    missing = [col for col in required_cols if col not in accumulation_df.columns]
    if missing:
        return pd.DataFrame(columns=required_cols)

    accum_df = accumulation_df[
        (accumulation_df['Close'] > accumulation_df['200ema']) &
        (accumulation_df['Close'] > accumulation_df['50ema']) &
        (accumulation_df['20ema'] > accumulation_df['50ema']) &
        (accumulation_df['30dv'] >= 5000) &  # Liquidity guard
        (accumulation_df['Accumulating'] == True)
    ]

    sort_cols = ['Accum_Score', 'CMF_30'] if 'Accum_Score' in accum_df.columns else ['Avg_Volume_Spike', 'AD_Slope']
    return accum_df.sort_values(by=sort_cols, ascending=[False, False]).reset_index(drop=True)


def save_accumulation_to_db(accum_df, db_path, table_name='SIGNAL_ACCUMULATION_STEADY', cooldown_days=10):
    """
    Append accumulation DataFrame to SQLite database,
    apply cooldown deduplication per Symbol (avoiding repetitive daily alerts),
    remove duplicates based on ['Symbol', 'Date'],
    sort by Date descending, and overwrite the table.
    """
    if accum_df is None or accum_df.empty:
        return True

    conn = sqlite3.connect(db_path)
    success = False

    try:
        try:
            existing_df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
        except Exception:
            existing_df = pd.DataFrame()

        accum_df = accum_df.copy()
        if "Date" in accum_df.columns:
            accum_df['Date'] = pd.to_datetime(accum_df['Date'], errors='coerce')
        if "Symbol" in accum_df.columns:
            accum_df['Symbol'] = accum_df['Symbol'].astype(str).str.strip()

        if not existing_df.empty:
            if "Date" in existing_df.columns:
                existing_df['Date'] = pd.to_datetime(existing_df['Date'], errors='coerce')
            if "Symbol" in existing_df.columns:
                existing_df['Symbol'] = existing_df['Symbol'].astype(str).str.strip()

            # Cooldown filter: skip new rows if Symbol was already signaled within cooldown_days
            if cooldown_days and cooldown_days > 0 and "Date" in accum_df.columns:
                latest_existing = existing_df.groupby('Symbol')['Date'].max().to_dict()
                keep_mask = []
                for _, row in accum_df.iterrows():
                    prev_dt = latest_existing.get(row['Symbol'])
                    if pd.isna(prev_dt) or (row['Date'] - prev_dt).days >= cooldown_days or row['Date'] == prev_dt:
                        keep_mask.append(True)
                    else:
                        keep_mask.append(False)
                accum_df = accum_df[keep_mask]

        # Combine with existing rows first so historical records are never overwritten or removed
        combined_df = pd.concat([existing_df, accum_df], ignore_index=True)
        combined_df.drop_duplicates(subset=['Symbol', 'Date'], keep='first', inplace=True)

        if "Date" in combined_df.columns:
            combined_df.sort_values(by="Date", ascending=False, inplace=True)

        combined_df.to_sql(table_name, conn, if_exists='replace', index=False)
        success = True

    except Exception as e:
        print(f"Error saving accumulation data: {e}")
        success = False
        raise

    finally:
        conn.close()

    return success
