"""Failsafe NSE Price-Band & Surveillance (ASM / ESM / GSM / IRP) Guardrails Updater.

Fetches public NSE archive CSVs (``sec_list.csv`` for daily price bands and
``REG_IND`` / ASM / ESM surveillance lists) and stores compact ``PRICE_BAND``
and ``SURVEILLANCE`` columns directly on ``STOCK_DETAILS`` in ``data/stocks.db``
(no new table; preserves prior values if NSE endpoints are unreachable).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import gzip
import io
import re
import sqlite3
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT_DIR / "data" / "stocks.db"

SEC_LIST_URLS = (
    "https://nsearchives.nseindia.com/content/equities/sec_list.csv",
    "https://archives.nseindia.com/content/equities/sec_list.csv",
)

REG_IND_URL_TEMPLATES = (
    "https://nsearchives.nseindia.com/content/cm/REG_IND{ddmmyy}.csv",
    "https://nsearchives.nseindia.com/content/cm/REG_IND{ddmmyyyy}.csv",
    "https://nsearchives.nseindia.com/content/equities/REG_IND{ddmmyy}.csv",
)

SURV_FALLBACK_URLS = (
    ("ESM", "https://nsearchives.nseindia.com/content/cm/esm-latest.csv"),
    ("ASM", "https://nsearchives.nseindia.com/content/cm/List_of_securities_shortlisted_under_ASM.csv"),
)

EQUITY_SERIES = {"EQ", "BE", "BZ", "SM", "ST", "BO", "T2T", "IT", ""}

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/plain,*/*",
    "Referer": "https://www.nseindia.com/",
}

ROMAN_TO_INT = {"I": "1", "II": "2", "III": "3", "IV": "4", "V": "5", "VI": "6"}


def _http_get_text(url: str, timeout: int = 12) -> Optional[str]:
    req = urllib.request.Request(url, headers=BROWSER_HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            raw = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
        text = raw.decode("utf-8", errors="replace")
        if "<html" in text[:400].lower():
            return None
        return text
    except Exception:
        return None


def _normalize_stage(raw: str) -> str:
    m = re.search(r"\b(VI|IV|V|III|II|I|[1-6])\b", str(raw or "").upper())
    if not m:
        return ""
    tok = m.group(1)
    return ROMAN_TO_INT.get(tok, tok)


def normalize_surveillance_tag(raw_label: str, default_kind: str = "") -> str:
    """Normalize verbose NSE surveillance strings into compact tags like ESM-1, ASM-LT1, GSM-2, IRP."""
    txt = re.sub(r"\s+", " ", str(raw_label or "").strip()).upper()
    if not txt or txt in {"-", "NA", "N/A", "NONE", "NIL", "NO", "0", "100", "NOT APPLICABLE"}:
        return ""

    stg = _normalize_stage(txt)
    if "ESM" in txt or default_kind == "ESM":
        return f"ESM-{stg}" if stg else "ESM"
    if "GSM" in txt or default_kind == "GSM":
        return f"GSM-{stg}" if stg else "GSM"
    if "ASM" in txt or default_kind == "ASM":
        if "SHORT" in txt or "ST ASM" in txt or "ST-ASM" in txt or "ASM-ST" in txt:
            return f"ASM-ST{stg}" if stg else "ASM-ST"
        if "LONG" in txt or "LT ASM" in txt or "LT-ASM" in txt or "ASM-LT" in txt:
            return f"ASM-LT{stg}" if stg else "ASM-LT"
        return f"ASM-{stg}" if stg else "ASM"
    if "IRP" in txt or "IBC" in txt or "INSOLVENCY" in txt:
        return "IRP"
    return ""


def _tag_severity(tag: str) -> int:
    t = str(tag or "").upper()
    if t.startswith("ESM"):
        return 5
    if t.startswith("GSM"):
        return 4
    if t.startswith("ASM-LT"):
        return 3
    if t.startswith("ASM"):
        return 2
    if t.startswith("IRP"):
        return 1
    return 0


def parse_nse_sec_list_csv(raw_text: str) -> Dict[str, int]:
    """Parse NSE sec_list.csv into {SYMBOL: int(band)} for equity series."""
    out: Dict[str, int] = {}
    if not raw_text:
        return out
    reader = csv.DictReader(io.StringIO(raw_text))
    for row in reader:
        if not row:
            continue
        norm = {str(k).strip().lower(): (str(v).strip() if v is not None else "") for k, v in row.items() if k}
        sym = (norm.get("symbol") or norm.get("scrip") or "").strip().upper()
        if not sym or sym == "SYMBOL":
            continue
        series = (norm.get("series") or "").strip().upper()
        if series not in EQUITY_SERIES:
            continue
        band_raw = (norm.get("band") or norm.get("price band") or norm.get("price_band") or "").strip()
        if not band_raw or "no" in band_raw.lower() or band_raw == "-":
            continue
        m = re.search(r"(\d+(?:\.\d+)?)", band_raw)
        if not m:
            continue
        try:
            band_int = int(round(float(m.group(1))))
        except ValueError:
            continue
        if 1 <= band_int <= 25:
            # Prefer EQ series if symbol appears multiple times
            if sym not in out or series == "EQ":
                out[sym] = band_int
    return out


def parse_nse_reg_ind_csv(raw_text: str, default_kind: str = "") -> Dict[str, str]:
    """Parse NSE REG_IND or ASM/ESM/GSM surveillance CSV into {SYMBOL: compact_tag}."""
    out: Dict[str, str] = {}
    if not raw_text:
        return out
    reader = csv.DictReader(io.StringIO(raw_text))
    for row in reader:
        if not row:
            continue
        norm = {str(k).strip().lower(): (str(v).strip() if v is not None else "") for k, v in row.items() if k}
        sym = (
            norm.get("symbol")
            or norm.get("nse symbol")
            or norm.get("scrip symbol")
            or norm.get("security symbol")
            or ""
        ).strip().upper()
        if not sym or sym in {"SYMBOL", "NSE SYMBOL"}:
            continue

        candidates = []
        for col_k, col_v in norm.items():
            # In NSE REG_IND CSVs, "100" is the official sentinel for Not Applicable / Clean
            if not col_v or col_v in {"-", "NA", "N/A", "0", "100", "NO", "NIL", "NOT APPLICABLE"}:
                continue
            if "esm" in col_k:
                tag = normalize_surveillance_tag(f"ESM {col_v}", "ESM")
                if tag:
                    candidates.append(tag)
            elif "gsm" in col_k:
                tag = normalize_surveillance_tag(f"GSM {col_v}", "GSM")
                if tag:
                    candidates.append(tag)
            elif "asm" in col_k or "surveillance" in col_k or "stage" in col_k or "category" in col_k:
                prefix = "LT ASM" if "long" in col_k or "lt" in col_k else ("ST ASM" if "short" in col_k or "st" in col_k else default_kind)
                tag = normalize_surveillance_tag(f"{prefix} {col_v}".strip(), default_kind)
                if tag:
                    candidates.append(tag)
            elif "irp" in col_k or "ibc" in col_k or "insolvency" in col_k:
                if col_v.upper() not in {"NO", "N", "FALSE", "0", "100"}:
                    candidates.append("IRP")

        if not candidates and default_kind:
            candidates.append(default_kind)

        if candidates:
            best = max(candidates, key=_tag_severity)
            prev = out.get(sym, "")
            if _tag_severity(best) >= _tag_severity(prev):
                out[sym] = best
    return out


def fetch_nse_guardrails(max_lookback_days: int = 7) -> Tuple[Dict[str, int], Dict[str, str]]:
    """Fetch (price_band_map, surveillance_map) from NSE public archives (failsafe)."""
    band_map: Dict[str, int] = {}
    for url in SEC_LIST_URLS:
        txt = _http_get_text(url)
        if txt:
            parsed = parse_nse_sec_list_csv(txt)
            if parsed:
                band_map = parsed
                break

    surv_map: Dict[str, str] = {}
    today = datetime.date.today()
    for offset in range(max_lookback_days + 1):
        dt = today - datetime.timedelta(days=offset)
        if dt.weekday() >= 5:
            continue
        ddmmyy = dt.strftime("%d%m%y")
        ddmmyyyy = dt.strftime("%d%m%Y")
        for tmpl in REG_IND_URL_TEMPLATES:
            url = tmpl.format(ddmmyy=ddmmyy, ddmmyyyy=ddmmyyyy)
            txt = _http_get_text(url)
            if txt:
                parsed = parse_nse_reg_ind_csv(txt)
                if parsed:
                    surv_map = parsed
                    break
        if surv_map:
            break

    if not surv_map:
        for kind, url in SURV_FALLBACK_URLS:
            txt = _http_get_text(url)
            if txt:
                parsed = parse_nse_reg_ind_csv(txt, default_kind=kind)
                for sym, tag in parsed.items():
                    if _tag_severity(tag) >= _tag_severity(surv_map.get(sym, "")):
                        surv_map[sym] = tag

    return band_map, surv_map


def ensure_guardrail_columns(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(STOCK_DETAILS)").fetchall()}
    if "PRICE_BAND" not in cols:
        conn.execute("ALTER TABLE STOCK_DETAILS ADD COLUMN PRICE_BAND INTEGER")
    if "SURVEILLANCE" not in cols:
        conn.execute("ALTER TABLE STOCK_DETAILS ADD COLUMN SURVEILLANCE TEXT")
    conn.commit()


def update_stock_guardrails(
    db_path: Path | str = DEFAULT_DB_PATH,
    band_map: Optional[Dict[str, int]] = None,
    surv_map: Optional[Dict[str, str]] = None,
) -> Dict[str, int]:
    """Update PRICE_BAND and SURVEILLANCE on STOCK_DETAILS without wiping on fetch failure."""
    if band_map is None and surv_map is None:
        band_map, surv_map = fetch_nse_guardrails()
    band_map = band_map or {}
    surv_map = surv_map or {}

    conn = sqlite3.connect(str(db_path))
    try:
        ensure_guardrail_columns(conn)
        band_updated = 0
        surv_updated = 0

        if band_map:
            conn.execute("UPDATE STOCK_DETAILS SET PRICE_BAND = NULL")
            conn.executemany(
                "UPDATE STOCK_DETAILS SET PRICE_BAND = ? WHERE UPPER(TRIM(SYMBOL)) = ?",
                [(int(b), sym) for sym, b in band_map.items()],
            )
            band_updated = conn.execute(
                "SELECT COUNT(DISTINCT UPPER(TRIM(SYMBOL))) FROM STOCK_DETAILS WHERE PRICE_BAND IS NOT NULL"
            ).fetchone()[0]

        if surv_map:
            conn.execute("UPDATE STOCK_DETAILS SET SURVEILLANCE = NULL")
            conn.executemany(
                "UPDATE STOCK_DETAILS SET SURVEILLANCE = ? WHERE UPPER(TRIM(SYMBOL)) = ?",
                [(str(tag), sym) for sym, tag in surv_map.items()],
            )
            surv_updated = conn.execute(
                "SELECT COUNT(DISTINCT UPPER(TRIM(SYMBOL))) FROM STOCK_DETAILS WHERE SURVEILLANCE IS NOT NULL AND TRIM(SURVEILLANCE) != ''"
            ).fetchone()[0]

        conn.commit()
        tight_bands = conn.execute(
            "SELECT COUNT(DISTINCT UPPER(TRIM(SYMBOL))) FROM STOCK_DETAILS WHERE PRICE_BAND IS NOT NULL AND PRICE_BAND <= 5"
        ).fetchone()[0]
        print(
            f"[nse_guardrails] PRICE_BAND={band_updated} stocks (<=5%: {tight_bands}) | "
            f"SURVEILLANCE={surv_updated} flagged stocks"
        )
        return {
            "band_fetched": len(band_map),
            "band_updated": int(band_updated),
            "tight_bands": int(tight_bands),
            "surv_fetched": len(surv_map),
            "surv_updated": int(surv_updated),
        }
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Update NSE PRICE_BAND and SURVEILLANCE on STOCK_DETAILS.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to SQLite DB")
    args = parser.parse_args()
    update_stock_guardrails(args.db)
