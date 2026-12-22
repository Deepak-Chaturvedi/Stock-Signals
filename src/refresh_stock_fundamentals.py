"""Monthly fundamentals cache stored directly on STOCK_DETAILS (zero new tables).

Columns added idempotently to STOCK_DETAILS:
    MCap, Capitalization, PE, PB, EPS, PS, debtToEquity, CashperShare, beta, META_UPDATED_DATE

Daily pipeline (src/ema_signal.py) reads fundamentals directly from STOCK_DETAILS
and only calls Yahoo Finance for brand-new symbols where META_UPDATED_DATE IS NULL.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import logging
import os
import random
import sqlite3
import time

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

FUNDAMENTAL_COLS = (
    ("MCap", "REAL"),
    ("Capitalization", "TEXT"),
    ("PE", "REAL"),
    ("PB", "REAL"),
    ("EPS", "REAL"),
    ("PS", "REAL"),
    ("debtToEquity", "REAL"),
    ("CashperShare", "REAL"),
    ("beta", "REAL"),
    ("META_UPDATED_DATE", "TEXT"),
)
FUNDAMENTAL_COL_NAMES = tuple(c for c, _ in FUNDAMENTAL_COLS)


def ensure_fundamental_columns(conn):
    """Idempotently add the fundamental cache columns to STOCK_DETAILS."""
    existing = {r[1] for r in conn.execute("PRAGMA table_info(STOCK_DETAILS)").fetchall()}
    added = []
    for col_name, col_type in FUNDAMENTAL_COLS:
        if col_name not in existing:
            conn.execute('ALTER TABLE STOCK_DETAILS ADD COLUMN "{}" {}'.format(col_name, col_type))
            added.append(col_name)
    if added:
        conn.commit()
        logger.info("Added STOCK_DETAILS columns: %s", ", ".join(added))
    return added


def _classify_mcap(mcap_crore):
    if mcap_crore is None or pd.isna(mcap_crore):
        return None
    val = float(mcap_crore)
    if val < 500:
        return "Nano Cap"
    if val < 1000:
        return "Micro Cap"
    if val < 5000:
        return "Small Cap"
    if val < 20000:
        return "Mid Cap"
    return "Large Cap"


def _to_float_or_none(val):
    if val is None or pd.isna(val):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if np.isnan(num) or np.isinf(num):
        return None
    return num


def _fetch_single_info(sym, max_retries=3, pause_sec=0.8):
    """Fetch fundamental fields for a single NSE symbol from yfinance .info."""
    if yf is None:
        return None
    full_sym = "{}.NS".format(sym)
    today_str = datetime.date.today().strftime("%Y-%m-%d")
    attempt = 0
    while attempt < max_retries:
        try:
            info = yf.Ticker(full_sym).info or {}
            if info:
                raw_mcap = _to_float_or_none(info.get("marketCap"))
                mcap_cr = round(raw_mcap / 1e7, 2) if raw_mcap is not None else None
                raw_de = _to_float_or_none(info.get("debtToEquity"))
                de_val = round(raw_de / 100.0, 4) if raw_de is not None else None
                if pause_sec > 0:
                    time.sleep(pause_sec + random.uniform(0.0, 0.15))
                return {
                    "SYMBOL": sym,
                    "MCap": mcap_cr,
                    "Capitalization": _classify_mcap(mcap_cr),
                    "PE": _to_float_or_none(info.get("trailingPE")),
                    "PB": _to_float_or_none(info.get("priceToBook")),
                    "EPS": _to_float_or_none(info.get("trailingEps")),
                    "PS": _to_float_or_none(info.get("priceToSalesTrailing12Months")),
                    "debtToEquity": de_val,
                    "CashperShare": _to_float_or_none(info.get("totalCashPerShare")),
                    "beta": _to_float_or_none(info.get("beta")),
                    "META_UPDATED_DATE": today_str,
                }
        except Exception as exc:
            attempt += 1
            if attempt < max_retries:
                time.sleep(max(pause_sec, 0.5) * (2 ** attempt))
            else:
                logger.warning("Failed to fetch fundamentals for %s: %s", sym, exc)
            continue
        attempt += 1
        if attempt < max_retries:
            time.sleep(max(pause_sec, 0.5) * (2 ** attempt))
    return None


def fetch_and_update_fundamentals(
    db_path,
    symbols=None,
    max_age_days=25,
    force=False,
    limit=None,
    max_workers=2,
    pause_sec=0.8,
    commit_every=100,
):
    """Fetch and persist monthly fundamentals on STOCK_DETAILS."""
    db_path = str(db_path)
    if not os.path.exists(db_path):
        raise FileNotFoundError("Database not found: {}".format(db_path))

    conn = sqlite3.connect(db_path)
    try:
        ensure_fundamental_columns(conn)
        row = conn.execute("SELECT MAX(UPDATE_DATE) FROM STOCK_DETAILS").fetchone()
        latest_upd = row[0] if row else None
        if not latest_upd:
            logger.warning("STOCK_DETAILS is empty — nothing to refresh.")
            return {"updated": 0, "failed": 0, "skipped": 0}

        if symbols is not None:
            target_syms = []
            seen = set()
            for s in symbols:
                su = str(s).strip().upper()
                if su and su not in seen:
                    seen.add(su)
                    target_syms.append(su)
        else:
            rows = conn.execute(
                "SELECT DISTINCT UPPER(TRIM(SYMBOL)) FROM STOCK_DETAILS "
                "WHERE EXCHANGE != 'BSE' AND UPDATE_DATE = ? ORDER BY 1",
                (latest_upd,),
            ).fetchall()
            target_syms = [r[0] for r in rows if r[0]]

        if not target_syms:
            return {"updated": 0, "failed": 0, "skipped": 0}

        skipped = 0
        if not force:
            cutoff_str = (datetime.date.today() - datetime.timedelta(days=int(max_age_days))).strftime("%Y-%m-%d")
            existing_meta = conn.execute(
                "SELECT UPPER(TRIM(SYMBOL)), MAX(META_UPDATED_DATE) FROM STOCK_DETAILS "
                "WHERE UPDATE_DATE = ? AND META_UPDATED_DATE IS NOT NULL GROUP BY UPPER(TRIM(SYMBOL))",
                (latest_upd,),
            ).fetchall()
            fresh_syms = {s for s, dt in existing_meta if dt and str(dt)[:10] >= cutoff_str}
            to_fetch = [s for s in target_syms if s not in fresh_syms]
            skipped = len(target_syms) - len(to_fetch)
        else:
            to_fetch = list(target_syms)

        if limit is not None and int(limit) > 0:
            to_fetch = to_fetch[:int(limit)]

        if not to_fetch:
            logger.info("All %d target symbols are fresh (max_age_days=%d). Skipped.", len(target_syms), max_age_days)
            return {"updated": 0, "failed": 0, "skipped": skipped}

        if yf is None:
            logger.warning("yfinance is unavailable — skipping fundamentals fetch.")
            return {"updated": 0, "failed": len(to_fetch), "skipped": skipped}

        logger.info(
            "Refreshing fundamentals for %d symbol(s) (skipped=%d fresh, workers=%d, force=%s)...",
            len(to_fetch), skipped, max_workers, force,
        )

        update_sql = (
            "UPDATE STOCK_DETAILS SET "
            "MCap=?, Capitalization=?, PE=?, PB=?, EPS=?, PS=?, "
            "debtToEquity=?, CashperShare=?, beta=?, META_UPDATED_DATE=? "
            "WHERE UPPER(TRIM(SYMBOL)) = ? AND UPDATE_DATE = ?"
        )

        updated = 0
        failed = 0
        pending_commit = 0
        workers = max(1, int(max_workers))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(_fetch_single_info, sym, 3, pause_sec): sym
                for sym in to_fetch
            }
            for idx, fut in enumerate(as_completed(future_map), 1):
                sym = future_map[fut]
                rec = None
                try:
                    rec = fut.result()
                except Exception as exc:
                    logger.warning("Worker error for %s: %s", sym, exc)
                if rec:
                    conn.execute(
                        update_sql,
                        (
                            rec["MCap"],
                            rec["Capitalization"],
                            rec["PE"],
                            rec["PB"],
                            rec["EPS"],
                            rec["PS"],
                            rec["debtToEquity"],
                            rec["CashperShare"],
                            rec["beta"],
                            rec["META_UPDATED_DATE"],
                            sym,
                            latest_upd,
                        ),
                    )
                    updated += 1
                    pending_commit += 1
                else:
                    failed += 1
                if pending_commit >= commit_every:
                    conn.commit()
                    pending_commit = 0
                if idx % 200 == 0 or idx == len(to_fetch):
                    logger.info(
                        "Progress: %d/%d (updated=%d, failed=%d)",
                        idx, len(to_fetch), updated, failed,
                    )

        if pending_commit > 0:
            conn.commit()

        logger.info(
            "Fundamentals refresh complete: updated=%d, failed=%d, skipped=%d",
            updated, failed, skipped,
        )
        return {"updated": updated, "failed": failed, "skipped": skipped}
    finally:
        conn.close()


def load_fundamentals_from_db(db_path, symbols):
    """Load latest cached fundamentals from STOCK_DETAILS for the given symbols."""
    sym_list = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
    out_cols = ["SYMBOL"] + list(FUNDAMENTAL_COL_NAMES)
    if not sym_list or not os.path.exists(str(db_path)):
        return pd.DataFrame(columns=out_cols)

    conn = sqlite3.connect(str(db_path))
    try:
        ensure_fundamental_columns(conn)
        placeholders = ",".join("?" for _ in sym_list)
        col_sql = ", ".join('"{}"'.format(c) for c in FUNDAMENTAL_COL_NAMES)
        query = (
            "SELECT SYMBOL, {cols} FROM ("
            "  SELECT UPPER(TRIM(SYMBOL)) AS SYMBOL, {cols}, "
            "    ROW_NUMBER() OVER ("
            "      PARTITION BY UPPER(TRIM(SYMBOL)) "
            "      ORDER BY UPDATE_DATE DESC, "
            "               CASE WHEN META_UPDATED_DATE IS NOT NULL AND TRIM(META_UPDATED_DATE) != '' THEN 0 ELSE 1 END ASC, "
            "               CASE UPPER(TRIM(EXCHANGE)) WHEN 'BOTH' THEN 0 WHEN 'NSE' THEN 1 ELSE 2 END ASC"
            "    ) AS _rn "
            "  FROM STOCK_DETAILS "
            "  WHERE UPPER(TRIM(SYMBOL)) IN ({ph})"
            ") WHERE _rn = 1"
        ).format(cols=col_sql, ph=placeholders)
        df = pd.read_sql_query(query, conn, params=sym_list)
        return df if not df.empty else pd.DataFrame(columns=out_cols)
    finally:
        conn.close()


def refresh_missing_fundamentals(db_path, symbols, max_workers=2, pause_sec=0.8):
    """Load fundamentals from STOCK_DETAILS and only fetch Yahoo .info for missing symbols."""
    sym_list = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
    df = load_fundamentals_from_db(db_path, sym_list)
    if not sym_list:
        return df

    cached_ok = set()
    if not df.empty and "META_UPDATED_DATE" in df.columns:
        valid = df[df["META_UPDATED_DATE"].notna() & (df["META_UPDATED_DATE"].astype(str).str.strip() != "")]
        cached_ok = set(valid["SYMBOL"].astype(str).str.strip().str.upper().tolist())

    missing = [s for s in sym_list if s not in cached_ok]
    if missing and yf is not None:
        logger.info("Fetching missing fundamentals for %d uncached symbol(s)...", len(missing))
        fetch_and_update_fundamentals(
            db_path,
            symbols=missing,
            force=True,
            max_workers=max_workers,
            pause_sec=pause_sec,
        )
        df = load_fundamentals_from_db(db_path, sym_list)
    elif missing:
        logger.info("Skipping %d uncached symbol(s) (yfinance unavailable).", len(missing))
    return df


def main():
    parser = argparse.ArgumentParser(description="Refresh monthly fundamentals on STOCK_DETAILS.")
    parser.add_argument("--db", default="data/stocks.db", help="Path to SQLite DB")
    parser.add_argument("--max-age-days", type=int, default=25, help="Refresh symbols older than N days")
    parser.add_argument("--force", action="store_true", help="Force refresh all target symbols")
    parser.add_argument("--limit", type=int, default=None, help="Optional max symbols to fetch")
    parser.add_argument("--workers", type=int, default=2, help="Max concurrent workers")
    parser.add_argument("--pause-sec", type=float, default=0.8, help="Delay between requests per worker")
    parser.add_argument("--symbols", default="", help="Optional comma-separated symbols to refresh")
    args = parser.parse_args()

    sym_list = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    fetch_and_update_fundamentals(
        db_path=args.db,
        symbols=sym_list,
        max_age_days=args.max_age_days,
        force=args.force,
        limit=args.limit,
        max_workers=args.workers,
        pause_sec=args.pause_sec,
    )


if __name__ == "__main__":
    main()
