"""One-time NSE MTO Delivery % EMA bootstrapper (5d / 20d / 50d + Spike).

Fetches the last ~110 calendar days (~75 trading days) of NSE MTO .DAT archives
(caching raw files in gitignored ``data/backups/delivery_cache/``), computes
``Delivery_Pct``, ``Deliv_EMA5``, ``Deliv_EMA20``, ``Deliv_EMA50``,
``Deliv_Spike``, ``Deliv_Days``, and ``Deliv_Updated_Date``, and merges them
onto ``STOCK_PRICES`` inside ``data/stocks.db`` without removing any rows.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from get_stocks_data import compute_delivery_emas, fetch_nse_delivery_history  # noqa: E402

DELIV_COLS = [
    "Delivery_Pct",
    "Deliv_EMA5",
    "Deliv_EMA20",
    "Deliv_EMA50",
    "Deliv_Spike",
    "Deliv_Days",
    "Deliv_Updated_Date",
]


def backfill_delivery_emas(
    db_path: Path,
    lookback_days: int = 110,
    cache_dir: Path | None = None,
) -> dict:
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    cdir = str(cache_dir or (ROOT_DIR / "data" / "backups" / "delivery_cache"))
    history = fetch_nse_delivery_history(lookback_calendar_days=lookback_days, cache_dir=cdir)
    if not history:
        raise RuntimeError("No NSE MTO delivery files fetched (network blocked or NSE unavailable).")

    deliv_df = compute_delivery_emas(history)
    if deliv_df.empty:
        raise RuntimeError("Parsed NSE MTO history produced zero EQ delivery rows.")

    conn = sqlite3.connect(str(db_path))
    try:
        sp_df = pd.read_sql("SELECT * FROM STOCK_PRICES", conn)
        before_rows = len(sp_df)
        sp_df["_sym"] = sp_df["SYMBOL"].astype(str).str.strip().str.upper()

        # Drop old delivery cols before clean merge (preserve all other columns & row count)
        drop_old = [c for c in DELIV_COLS if c in sp_df.columns]
        if drop_old:
            sp_df = sp_df.drop(columns=drop_old)

        deliv_merge = deliv_df.rename(columns={"Symbol": "_sym"})
        merged = sp_df.merge(deliv_merge, on="_sym", how="left").drop(columns=["_sym"])

        if len(merged) != before_rows:
            raise RuntimeError(f"STOCK_PRICES row count changed: {before_rows} -> {len(merged)}")

        merged.to_sql("STOCK_PRICES", conn, if_exists="replace", index=False)
        conn.commit()

        pop_cnt = int(merged["Deliv_EMA20"].notna().sum())
        max_dt = str(deliv_df["Deliv_Updated_Date"].max())
        min_dt = history[0][0]
        print(
            f"Updated STOCK_PRICES delivery EMAs: {pop_cnt}/{len(merged)} symbols populated "
            f"from {len(history)} NSE MTO days ({min_dt} -> {max_dt})."
        )
        return {
            "trading_days": len(history),
            "min_date": min_dt,
            "max_date": max_dt,
            "total_rows": len(merged),
            "populated": pop_cnt,
        }
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap NSE Delivery % EMAs into STOCK_PRICES")
    parser.add_argument("--db", default=str(ROOT_DIR / "data" / "stocks.db"))
    parser.add_argument("--lookback-days", type=int, default=110)
    parser.add_argument("--cache-dir", default=str(ROOT_DIR / "data" / "backups" / "delivery_cache"))
    args = parser.parse_args()
    backfill_delivery_emas(Path(args.db), lookback_days=args.lookback_days, cache_dir=Path(args.cache_dir))


if __name__ == "__main__":
    main()
