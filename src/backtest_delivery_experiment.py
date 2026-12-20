"""Download & cache 2021-2026 NSE MTO archives and compute leak-free signal-day delivery features.

Stores raw .DAT files in gitignored ``data/backups/delivery_cache/`` and outputs
``data/backups/delivery_signal_features.pkl`` for walk-forward backtesting via
``src/run_backtest_benchmark.py --test-delivery``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import sqlite3
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from get_stocks_data import parse_nse_mto_text  # noqa: E402

CACHE_DIR = ROOT_DIR / "data" / "backups" / "delivery_cache"
DB_PATH = ROOT_DIR / "data" / "stocks.db"
OUT_PKL = ROOT_DIR / "data" / "backups" / "delivery_signal_features.pkl"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "text/plain,text/csv,*/*",
    "Referer": "https://www.nseindia.com/",
}


def _download_one(dt: datetime.date, cache_dir: Path, timeout: int = 8) -> str:
    tag = dt.strftime("%d%m%Y")
    path = cache_dir / f"MTO_{tag}.DAT"
    if path.exists() and path.stat().st_size > 0:
        return "cached"
    url = f"https://nsearchives.nseindia.com/archives/equities/mto/MTO_{tag}.DAT"
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        if text and "20," in text:
            path.write_text(text, encoding="utf-8")
            return "downloaded"
        return "empty"
    except Exception:
        return "miss"


def download_history(
    start_str: str = "2021-10-01",
    end_str: str = "2026-12-18",
    cache_dir: Path = CACHE_DIR,
    workers: int = 8,
) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    start_dt = datetime.date.fromisoformat(start_str)
    end_dt = datetime.date.fromisoformat(end_str)
    days = []
    cur = start_dt
    while cur <= end_dt:
        if cur.weekday() < 5:
            days.append(cur)
        cur += datetime.timedelta(days=1)

    stats = {"cached": 0, "downloaded": 0, "empty": 0, "miss": 0}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_download_one, d, cache_dir) for d in days]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            stats[res] = stats.get(res, 0) + 1

    print(
        f"NSE MTO archive sync ({start_str} -> {end_str}, {len(days)} weekdays): "
        f"downloaded={stats['downloaded']}, cached={stats['cached']}, "
        f"miss/holiday={stats['miss']}, empty={stats['empty']}"
    )
    return stats


def compute_signal_day_features(
    db_path: Path = DB_PATH,
    cache_dir: Path = CACHE_DIR,
    out_pkl: Path = OUT_PKL,
) -> pd.DataFrame:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        sr_keys = pd.read_sql_query(
            "SELECT DISTINCT UPPER(TRIM(Symbol)) AS Symbol, DATE(Signal_date) AS Signal_date_str, ret_6m "
            "FROM SIGNAL_RETURNS WHERE Signal_date >= '2022-01-01'",
            conn,
        )
    finally:
        conn.close()

    # Map each trading date -> set of Symbols that have a signal on that date
    targets_by_date: dict[str, set[str]] = {}
    for _, r in sr_keys.iterrows():
        dt_s = str(r["Signal_date_str"] or "")
        sym = str(r["Symbol"] or "")
        if dt_s and sym:
            targets_by_date.setdefault(dt_s, set()).add(sym)

    # Sort cached .DAT files chronologically by DDMMYYYY
    dated_files = []
    for p in cache_dir.glob("MTO_*.DAT"):
        stem = p.stem.replace("MTO_", "")
        if len(stem) != 8 or not stem.isdigit():
            continue
        try:
            dt = datetime.datetime.strptime(stem, "%d%m%Y").date()
            dated_files.append((dt.strftime("%Y-%m-%d"), p))
        except ValueError:
            continue
    dated_files.sort(key=lambda x: x[0])

    print(f"Streaming {len(dated_files)} cached MTO files ({dated_files[0][0]} -> {dated_files[-1][0]})...")

    a5, a20, a50 = 2.0 / 6.0, 2.0 / 21.0, 2.0 / 51.0
    state: dict[str, tuple[float, float, float, float, int]] = {}
    captured_rows = []

    for dt_str, fpath in dated_files:
        text = fpath.read_text(encoding="utf-8", errors="replace")
        dmap = parse_nse_mto_text(text)
        for sym, val in dmap.items():
            if sym not in state:
                state[sym] = (val, val, val, val, 1)
            else:
                _, e5, e20, e50, n = state[sym]
                e5 = a5 * val + (1.0 - a5) * e5
                e20 = a20 * val + (1.0 - a20) * e20
                e50 = a50 * val + (1.0 - a50) * e50
                state[sym] = (val, e5, e20, e50, n + 1)

        if dt_str in targets_by_date:
            for sym in targets_by_date[dt_str]:
                st = state.get(sym)
                if st is None:
                    continue
                last_v, e5, e20, e50, n = st
                spike = (last_v / e20) if e20 > 0 else np.nan
                ratio_5_50 = (e5 / e50) if e50 > 0 else np.nan
                captured_rows.append({
                    "Symbol": sym,
                    "Signal_date_str": dt_str,
                    "Deliv_Pct": round(last_v, 2),
                    "Deliv_EMA5": round(e5, 2),
                    "Deliv_EMA20": round(e20, 2),
                    "Deliv_EMA50": round(e50, 2),
                    "Deliv_Spike": round(spike, 3) if np.isfinite(spike) else np.nan,
                    "Deliv_5_50": round(ratio_5_50, 3) if np.isfinite(ratio_5_50) else np.nan,
                    "Deliv_Days": n,
                })

    feat_df = pd.DataFrame(captured_rows).drop_duplicates(subset=["Symbol", "Signal_date_str"], keep="last")
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_pickle(out_pkl)

    merged = sr_keys.merge(feat_df, on=["Symbol", "Signal_date_str"], how="left")
    tot = len(merged)
    cov_tot = int(merged["Deliv_EMA20"].notna().sum())
    mat = merged.dropna(subset=["ret_6m"])
    cov_mat = int(mat["Deliv_EMA20"].notna().sum())
    print(f"Saved {len(feat_df):,} signal-day delivery rows -> {out_pkl}")
    print(f"Coverage (all 2022+ signals): {cov_tot:,}/{tot:,} ({cov_tot/max(1,tot)*100:.1f}%)")
    print(f"Coverage (matured ret_6m):    {cov_mat:,}/{len(mat):,} ({cov_mat/max(1,len(mat))*100:.1f}%)")
    return feat_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--compute-only", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.compute_only:
        download_history(workers=args.workers)
    if not args.download_only:
        compute_signal_day_features()


if __name__ == "__main__":
    main()
