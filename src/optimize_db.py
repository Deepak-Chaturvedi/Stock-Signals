"""Zero-loss SQLite storage optimizer for ``data/stocks.db``.

Safely shrinks the database without losing any historical information:
1. Creates a timestamped backup under ``data/backups/`` before modifying anything.
2. Drops strictly redundant/derivable fixed-horizon columns from ``SIGNAL_RETURNS``
   (the 42 columns in ``REDUNDANT_RETURN_COLS``: ``ret_{h}_perc``, ``ret_{h}_price``,
   ``ret_{h}_date``, ``ret_{h}_max_price``, ``ret_{h}_max_date``, ``ret_{h}_dd_price``,
   ``ret_{h}_dd_date`` for ``ret_1w..ret_1y``). Spot-checks 50 rows first to confirm
   that ``Updated_Signal_Price * (1 + ret_1m/100)`` matches ``ret_1m_price`` within 0.15%.
   All ``ret_sinceSignal*``, ``Signal_Price``, ``Updated_Signal_Price``, ``current_price``,
   ``sim_*``, and ``STRUCTURAL_COLS`` are preserved intact.
3. Deduplicates ``STOCK_DETAILS`` keeping ``MAX(UPDATE_DATE)`` per
   ``(COALESCE(ISIN_NUMBER, ''), UPPER(TRIM(SYMBOL)), UPPER(TRIM(EXCHANGE)))`` so every
   historical ISIN mapping used by ``build_isin_map.py`` is preserved.
4. Runs ``VACUUM`` and ``PRAGMA integrity_check`` (restoring backup on failure).
"""

from __future__ import annotations

import argparse
import datetime
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from signal_returns import REDUNDANT_RETURN_COLS  # noqa: E402


def _table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
    ]
    return {t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables}


def _spot_check_derivable_prices(conn: sqlite3.Connection, sample_size: int = 50) -> tuple[int, float]:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(SIGNAL_RETURNS)").fetchall()}
    if not {"Updated_Signal_Price", "ret_1m", "ret_1m_price"}.issubset(cols):
        return 0, 0.0
    rows = conn.execute(
        """
        SELECT Updated_Signal_Price, ret_1m, ret_1m_price
        FROM SIGNAL_RETURNS
        WHERE Updated_Signal_Price > 0 AND ret_1m IS NOT NULL AND ret_1m_price IS NOT NULL
        LIMIT ?
        """,
        (sample_size,),
    ).fetchall()
    max_err_pct = 0.0
    for usp, ret_1m, price_1m in rows:
        derived = float(usp) * (1.0 + float(ret_1m) / 100.0)
        actual = float(price_1m)
        if actual <= 0:
            continue
        err_pct = abs(derived - actual) / actual * 100.0
        if err_pct > max_err_pct:
            max_err_pct = err_pct
        if err_pct > 0.15:
            raise ValueError(
                f"Spot-check mismatch: usp={usp}, ret_1m={ret_1m}, "
                f"derived={derived:.4f}, actual={actual:.4f} (err={err_pct:.4f}%)"
            )
    return len(rows), max_err_pct


def optimize_database(
    db_path: Path,
    backup_dir: Path | None = None,
    skip_backup: bool = False,
) -> dict:
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    size_before_mb = db_path.stat().st_size / (1024 * 1024)
    backup_path = None
    if not skip_backup:
        bdir = Path(backup_dir) if backup_dir else db_path.parent / "backups"
        bdir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = bdir / f"stocks_pre_optimize_{stamp}.db"
        shutil.copy2(db_path, backup_path)
        print(f"Backup created: {backup_path} ({size_before_mb:.2f} MB)")

    try:
        conn = sqlite3.connect(str(db_path))
        try:
            counts_before = _table_counts(conn)
            sr_cols_before = [r[1] for r in conn.execute("PRAGMA table_info(SIGNAL_RETURNS)").fetchall()]

            checked, max_err = _spot_check_derivable_prices(conn, sample_size=50)
            if checked:
                print(
                    f"Spot-check passed: {checked} rows verified "
                    f"(max derivable ret_1m_price diff = {max_err:.4f}% <= 0.15%)"
                )

            # 1. Drop redundant columns from SIGNAL_RETURNS (preserving exact order of remaining cols)
            drop_set = set(REDUNDANT_RETURN_COLS)
            keep_cols = [c for c in sr_cols_before if c not in drop_set]
            dropped_cols = [c for c in sr_cols_before if c in drop_set]
            if dropped_cols:
                cols_sql = ", ".join(f'"{c}"' for c in keep_cols)
                conn.execute("BEGIN")
                conn.execute(f"CREATE TABLE SIGNAL_RETURNS_OPT AS SELECT {cols_sql} FROM SIGNAL_RETURNS")
                sr_before = counts_before.get("SIGNAL_RETURNS", 0)
                sr_opt = conn.execute("SELECT COUNT(*) FROM SIGNAL_RETURNS_OPT").fetchone()[0]
                if sr_before != sr_opt:
                    raise RuntimeError(f"SIGNAL_RETURNS row count mismatch: {sr_before} != {sr_opt}")
                conn.execute("DROP TABLE SIGNAL_RETURNS")
                conn.execute("ALTER TABLE SIGNAL_RETURNS_OPT RENAME TO SIGNAL_RETURNS")
                conn.commit()
                print(
                    f"SIGNAL_RETURNS optimized: dropped {len(dropped_cols)} redundant cols "
                    f"({len(sr_cols_before)} -> {len(keep_cols)} cols), {sr_opt:,} rows preserved."
                )
            else:
                print(f"SIGNAL_RETURNS already optimized ({len(sr_cols_before)} cols).")

            # 2. Deduplicate STOCK_DETAILS keeping MAX(UPDATE_DATE) per (ISIN, SYMBOL, EXCHANGE)
            # Dynamically preserves all columns (including SECTOR, INDUSTRY, PULSE_INDEX).
            sd_before = counts_before.get("STOCK_DETAILS", 0)
            if sd_before > 0:
                sd_cols = [r[1] for r in conn.execute("PRAGMA table_info(STOCK_DETAILS)").fetchall()]
                sd_cols_sql = ", ".join(f'"{c}"' for c in sd_cols)
                distinct_keys_before = conn.execute(
                    """
                    SELECT COUNT(*) FROM (
                        SELECT 1 FROM STOCK_DETAILS
                        GROUP BY COALESCE(ISIN_NUMBER, ''), UPPER(TRIM(SYMBOL)), UPPER(TRIM(EXCHANGE))
                    )
                    """
                ).fetchone()[0]
                conn.execute("BEGIN")
                conn.execute(
                    f"""
                    CREATE TABLE STOCK_DETAILS_OPT AS
                    SELECT {sd_cols_sql}
                    FROM (
                        SELECT
                            {sd_cols_sql},
                            ROW_NUMBER() OVER (
                                PARTITION BY COALESCE(ISIN_NUMBER, ''), UPPER(TRIM(SYMBOL)), UPPER(TRIM(EXCHANGE))
                                ORDER BY UPDATE_DATE DESC, LISTING_DATE DESC
                            ) AS _rn
                        FROM STOCK_DETAILS
                    )
                    WHERE _rn = 1
                    """
                )
                sd_after = conn.execute("SELECT COUNT(*) FROM STOCK_DETAILS_OPT").fetchone()[0]
                if sd_after != distinct_keys_before:
                    raise RuntimeError(
                        f"STOCK_DETAILS unique key mismatch: {sd_after} != {distinct_keys_before}"
                    )
                conn.execute("DROP TABLE STOCK_DETAILS")
                conn.execute("ALTER TABLE STOCK_DETAILS_OPT RENAME TO STOCK_DETAILS")
                conn.commit()
                print(
                    f"STOCK_DETAILS deduplicated: {sd_before:,} -> {sd_after:,} rows "
                    f"(all {distinct_keys_before:,} distinct (ISIN, SYMBOL, EXCHANGE) tuples preserved)."
                )

            # 3. Verify integrity & VACUUM
            counts_after = _table_counts(conn)
            for t, cnt_b in counts_before.items():
                if t in ("STOCK_DETAILS",):
                    continue
                if counts_after.get(t) != cnt_b:
                    raise RuntimeError(
                        f"Unexpected row count change in {t}: {cnt_b} -> {counts_after.get(t)}"
                    )

            print("Running VACUUM...")
            conn.execute("VACUUM")
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise RuntimeError(f"PRAGMA integrity_check failed: {integrity}")
            print(f"PRAGMA integrity_check: {integrity}")
        finally:
            conn.close()
    except Exception:
        if backup_path and backup_path.exists():
            shutil.copy2(backup_path, db_path)
            print(f"ERROR encountered — restored database from backup: {backup_path}")
        raise

    size_after_mb = db_path.stat().st_size / (1024 * 1024)
    saved_mb = size_before_mb - size_after_mb
    pct = (saved_mb / size_before_mb * 100.0) if size_before_mb > 0 else 0.0
    print(
        f"Size: {size_before_mb:.2f} MB -> {size_after_mb:.2f} MB "
        f"(saved {saved_mb:.2f} MB, -{pct:.1f}%)"
    )
    return {
        "size_before_mb": round(size_before_mb, 2),
        "size_after_mb": round(size_after_mb, 2),
        "saved_mb": round(saved_mb, 2),
        "dropped_cols": len(dropped_cols),
        "counts_before": counts_before,
        "counts_after": counts_after,
        "integrity": "ok",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-loss SQLite optimizer for stocks.db")
    parser.add_argument("--db", default=str(ROOT_DIR / "data" / "stocks.db"))
    parser.add_argument("--backup-dir", default=str(ROOT_DIR / "data" / "backups"))
    parser.add_argument("--skip-backup", action="store_true")
    args = parser.parse_args()
    optimize_database(Path(args.db), Path(args.backup_dir), skip_backup=args.skip_backup)


if __name__ == "__main__":
    main()
