import csv
import glob
import json
import os
import re
import sqlite3

ISIN_RE = re.compile(r"^IN[A-Z0-9]{10}$")


def latest_file(pattern):
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No files matching {pattern}")
    return matches[-1]


def build_isin_map(root_dir=None):
    base = root_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sec_dir = os.path.join(base, "data", "securities")
    bse_path = latest_file(os.path.join(sec_dir, "BSE_Equity_*.csv"))
    nse_path = latest_file(os.path.join(sec_dir, "EQUITY_L_*.csv"))

    isin_map = {}

    # Layer 1: Historical STOCK_DETAILS snapshots (older -> newer, BSE -> NSE/BOTH)
    db_path = os.path.join(base, "data", "stocks.db")
    if os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute(
                """
                SELECT ISIN_NUMBER, SYMBOL, EXCHANGE, UPDATE_DATE
                FROM STOCK_DETAILS
                WHERE ISIN_NUMBER IS NOT NULL AND SYMBOL IS NOT NULL
                ORDER BY UPDATE_DATE ASC,
                         CASE UPPER(TRIM(EXCHANGE))
                           WHEN 'BSE' THEN 0
                           WHEN 'NSE' THEN 1
                           WHEN 'BOTH' THEN 2
                           ELSE 0
                         END ASC
                """
            ).fetchall()
            for raw_isin, raw_sym, _ex, _dt in rows:
                isin = (raw_isin or "").strip().upper()
                sym = (raw_sym or "").strip().upper()
                if ISIN_RE.match(isin) and sym:
                    isin_map[isin] = sym
        finally:
            conn.close()

    # Layer 2 & 3: Latest BSE first, then NSE so active NSE tickers take precedence
    with open(bse_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            row = {k.strip(): v for k, v in raw_row.items() if k}
            isin = (row.get("ISIN No") or "").strip().upper()
            sym = (row.get("Security Id") or "").strip().upper()
            if ISIN_RE.match(isin) and sym:
                isin_map[isin] = sym

    with open(nse_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            row = {k.strip(): v for k, v in raw_row.items() if k}
            isin = (row.get("ISIN NUMBER") or "").strip().upper()
            sym = (row.get("SYMBOL") or "").strip().upper()
            if ISIN_RE.match(isin) and sym:
                isin_map[isin] = sym

    out_path = os.path.join(base, "docs", "isin_map.json")
    with open(out_path, mode="w", encoding="utf-8") as f:
        json.dump(isin_map, f, separators=(",", ":"), sort_keys=True)

    print(f"Mapped {len(isin_map)} ISINs from BSE ({os.path.basename(bse_path)}) + NSE ({os.path.basename(nse_path)}) -> {out_path}")
    return isin_map


if __name__ == "__main__":
    build_isin_map()
