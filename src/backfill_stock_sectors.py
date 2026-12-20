"""Populate ``SECTOR``, ``INDUSTRY``, and ``PULSE_INDEX`` directly on ``STOCK_DETAILS``.

Per project rules (``AGENTS.md``), keeps all per-symbol metadata inside the existing
``STOCK_DETAILS`` table (zero new tables, ~80-120 KB growth).

Uses official NSE index constituent CSVs from ``https://www.niftyindices.com/IndexConstituent/``:
- Broad CSVs (``Nifty Total Market``, ``Nifty 500``, ``Nifty Microcap 250``) for Industry/Sector.
- All 12 ``MARKET_PULSE`` sectoral index CSVs for exact 1-to-1 ``PULSE_INDEX`` membership.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import http.cookiejar
import io
import json
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "stocks.db"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "text/csv,text/plain,*/*",
    "Referer": "https://www.niftyindices.com/",
}

BROAD_CSVS = [
    "ind_niftytotalmarket_list.csv",
    "ind_nifty500list.csv",
    "ind_niftymicrocap250_list.csv",
]

# Order: more specific indices (PSU Bank, Bank) after broader ones so exact pulse index wins
SECTOR_CSVS = [
    ("ind_niftyinfralist.csv", "Nifty Infra"),
    ("ind_niftyenergylist.csv", "Nifty Energy"),
    ("ind_niftyfinancelist.csv", "Nifty FinService"),
    ("ind_niftybanklist.csv", "Nifty Bank"),
    ("ind_niftypsubanklist.csv", "Nifty PSU Bank"),
    ("ind_niftyitlist.csv", "Nifty IT"),
    ("ind_niftypharmalist.csv", "Nifty Pharma"),
    ("ind_niftyautolist.csv", "Nifty Auto"),
    ("ind_niftyfmcglist.csv", "Nifty FMCG"),
    ("ind_niftymetallist.csv", "Nifty Metal"),
    ("ind_niftyrealtylist.csv", "Nifty Realty"),
    ("ind_niftymedialist.csv", "Nifty Media"),
]

# Fallback Industry -> (Clean Sector Label, Pulse Index or None)
INDUSTRY_FALLBACK_MAP = {
    "information technology": ("IT", "Nifty IT"),
    "healthcare": ("Pharma & Health", "Nifty Pharma"),
    "automobile and auto components": ("Auto", "Nifty Auto"),
    "fast moving consumer goods": ("FMCG", "Nifty FMCG"),
    "metals & mining": ("Metals", "Nifty Metal"),
    "realty": ("Realty", "Nifty Realty"),
    "oil gas & consumable fuels": ("Energy & Oil", "Nifty Energy"),
    "power": ("Power", "Nifty Energy"),
    "construction": ("Infra & Const.", "Nifty Infra"),
    "capital goods": ("Capital Goods", "Nifty Infra"),
    "telecommunication": ("Telecom", "Nifty Infra"),
    "financial services": ("Financials", "Nifty FinService"),
    "media entertainment & publication": ("Media", "Nifty Media"),
    "chemicals": ("Chemicals", None),
    "consumer durables": ("Consumer Durables", None),
    "consumer services": ("Consumer Services", None),
    "textiles": ("Textiles", None),
    "services": ("Services", None),
    "construction materials": ("Cement & Materials", None),
    "forest materials": ("Paper & Forest", None),
    "utilities": ("Utilities", "Nifty Energy"),
    "diversified": ("Diversified", None),
}

PULSE_TO_SHORT_SECTOR = {
    "Nifty Bank": "Banking",
    "Nifty PSU Bank": "PSU Bank",
    "Nifty FinService": "Financials",
    "Nifty IT": "IT",
    "Nifty Pharma": "Pharma & Health",
    "Nifty Auto": "Auto",
    "Nifty FMCG": "FMCG",
    "Nifty Metal": "Metals",
    "Nifty Realty": "Realty",
    "Nifty Energy": "Energy",
    "Nifty Infra": "Infra",
    "Nifty Media": "Media",
}


def _fetch_csv_rows(filename: str, timeout: int = 12) -> list:
    url = f"https://www.niftyindices.com/IndexConstituent/{filename}"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    return [row for row in reader if row]


def _normalize_industry(raw_ind: str) -> tuple:
    ind = (raw_ind or "").strip()
    if not ind:
        return None, None
    key = ind.lower()
    if key in INDUSTRY_FALLBACK_MAP:
        return INDUSTRY_FALLBACK_MAP[key]
    return ind, None


def _ensure_sector_columns(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(STOCK_DETAILS)").fetchall()}
    for col in ("SECTOR", "INDUSTRY", "PULSE_INDEX"):
        if col not in cols:
            conn.execute(f"ALTER TABLE STOCK_DETAILS ADD COLUMN {col} TEXT")
    conn.commit()


def backfill_stock_sectors(db_path: Path = DB_PATH) -> dict:
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    # symbol -> {"sector": ..., "industry": ..., "pulse_index": ...}
    mapping: dict = {}
    fetched_broad = 0
    fetched_sector = 0

    for fname in BROAD_CSVS:
        try:
            rows = _fetch_csv_rows(fname)
            fetched_broad += 1
            print(f"Fetched {fname}: {len(rows)} rows")
            for r in rows:
                sym = str(r.get("Symbol") or "").strip().upper()
                ind = str(r.get("Industry") or "").strip()
                if not sym:
                    continue
                sec_lbl, pulse_fb = _normalize_industry(ind)
                entry = mapping.setdefault(sym, {"sector": None, "industry": None, "pulse_index": None})
                if ind and not entry["industry"]:
                    entry["industry"] = ind
                if sec_lbl and not entry["sector"]:
                    entry["sector"] = sec_lbl
                if pulse_fb and not entry["pulse_index"]:
                    entry["pulse_index"] = pulse_fb
        except Exception as exc:
            print(f"Warning: skipped {fname} ({exc})")

    for fname, pulse_name in SECTOR_CSVS:
        try:
            rows = _fetch_csv_rows(fname)
            fetched_sector += 1
            print(f"Fetched {fname} -> {pulse_name}: {len(rows)} rows")
            for r in rows:
                sym = str(r.get("Symbol") or "").strip().upper()
                ind = str(r.get("Industry") or "").strip()
                if not sym:
                    continue
                entry = mapping.setdefault(sym, {"sector": None, "industry": None, "pulse_index": None})
                entry["pulse_index"] = pulse_name
                if ind and not entry["industry"]:
                    entry["industry"] = ind
                if not entry["sector"]:
                    entry["sector"] = PULSE_TO_SHORT_SECTOR.get(pulse_name, pulse_name.replace("Nifty ", ""))
        except Exception as exc:
            print(f"Warning: skipped {fname} ({exc})")

    if not mapping:
        raise RuntimeError("No constituent CSVs could be fetched from niftyindices.com.")

    conn = sqlite3.connect(str(db_path))
    try:
        _ensure_sector_columns(conn)
        updates = [
            (v["sector"], v["industry"], v["pulse_index"], sym)
            for sym, v in mapping.items()
        ]
        conn.executemany(
            """
            UPDATE STOCK_DETAILS
            SET SECTOR = COALESCE(?, SECTOR),
                INDUSTRY = COALESCE(?, INDUSTRY),
                PULSE_INDEX = COALESCE(?, PULSE_INDEX)
            WHERE UPPER(TRIM(SYMBOL)) = ?
            """,
            updates,
        )
        conn.commit()

        sd_tot, sd_sec, sd_pi = conn.execute(
            "SELECT COUNT(DISTINCT UPPER(TRIM(SYMBOL))), "
            "COUNT(DISTINCT CASE WHEN SECTOR IS NOT NULL AND SECTOR != '' THEN UPPER(TRIM(SYMBOL)) END), "
            "COUNT(DISTINCT CASE WHEN PULSE_INDEX IS NOT NULL AND PULSE_INDEX != '' THEN UPPER(TRIM(SYMBOL)) END) "
            "FROM STOCK_DETAILS"
        ).fetchone()
        sp_tot, sp_sec = conn.execute(
            """
            SELECT COUNT(DISTINCT UPPER(TRIM(p.SYMBOL))),
                   COUNT(DISTINCT CASE WHEN d.SECTOR IS NOT NULL AND d.SECTOR != '' THEN UPPER(TRIM(p.SYMBOL)) END)
            FROM STOCK_PRICES p
            LEFT JOIN (
                SELECT UPPER(TRIM(SYMBOL)) AS sym, MAX(SECTOR) AS SECTOR
                FROM STOCK_DETAILS GROUP BY UPPER(TRIM(SYMBOL))
            ) d ON UPPER(TRIM(p.SYMBOL)) = d.sym
            """
        ).fetchone()
        sr_tot, sr_sec = conn.execute(
            """
            SELECT COUNT(DISTINCT UPPER(TRIM(r.Symbol))),
                   COUNT(DISTINCT CASE WHEN d.SECTOR IS NOT NULL AND d.SECTOR != '' THEN UPPER(TRIM(r.Symbol)) END)
            FROM SIGNAL_RECOMMENDATIONS r
            LEFT JOIN (
                SELECT UPPER(TRIM(SYMBOL)) AS sym, MAX(SECTOR) AS SECTOR
                FROM STOCK_DETAILS GROUP BY UPPER(TRIM(SYMBOL))
            ) d ON UPPER(TRIM(r.Symbol)) = d.sym
            """
        ).fetchone()

        print(
            f"STOCK_DETAILS mapped: {sd_sec}/{sd_tot} symbols (PULSE_INDEX: {sd_pi}) | "
            f"STOCK_PRICES: {sp_sec}/{sp_tot} | SIGNAL_RECOMMENDATIONS: {sr_sec}/{sr_tot}"
        )
        return {
            "fetched_broad": fetched_broad,
            "fetched_sector": fetched_sector,
            "csv_symbols": len(mapping),
            "sd_mapped": sd_sec,
            "sd_pulse": sd_pi,
            "sp_mapped": sp_sec,
            "sr_mapped": sr_sec,
        }
    finally:
        conn.close()


def _map_yahoo_sector_industry(yf_sector: str, yf_industry: str) -> tuple:
    sec = (yf_sector or "").strip()
    ind = (yf_industry or "").strip()
    if not sec and not ind:
        return None, None, None
    s_low = sec.lower()
    i_low = ind.lower()

    if s_low == "technology":
        return "IT", ind, "Nifty IT"
    if s_low == "healthcare":
        return "Pharma & Health", ind, "Nifty Pharma"
    if s_low == "financial services":
        if "bank" in i_low:
            return "Banking", ind, "Nifty Bank"
        return "Financials", ind, "Nifty FinService"
    if s_low == "energy":
        return "Energy & Oil", ind, "Nifty Energy"
    if s_low == "utilities":
        return "Power", ind, "Nifty Energy"
    if s_low == "consumer defensive":
        return "FMCG", ind, "Nifty FMCG"
    if s_low == "real estate":
        return "Realty", ind, "Nifty Realty"
    if s_low == "basic materials":
        if any(k in i_low for k in ("metal", "steel", "copper", "alumin", "mining", "zinc", "gold", "silver", "iron")):
            return "Metals", ind, "Nifty Metal"
        if any(k in i_low for k in ("chem", "fertil", "agric")):
            return "Chemicals", ind, None
        if any(k in i_low for k in ("building", "cement", "construct")):
            return "Cement & Materials", ind, None
        return "Materials", ind, None
    if s_low == "consumer cyclical":
        if any(k in i_low for k in ("auto", "motor", "tire", "tyre")):
            return "Auto", ind, "Nifty Auto"
        if any(k in i_low for k in ("apparel", "textile", "footwear", "luxury")):
            return "Textiles", ind, None
        return "Consumer", ind, None
    if s_low == "communication services":
        if "telecom" in i_low:
            return "Telecom", ind, "Nifty Infra"
        return "Media", ind, "Nifty Media"
    if s_low == "industrials":
        return "Industrials", ind, "Nifty Infra"
    return (sec or ind), ind, None


class _YahooCrumbSession:
    def __init__(self) -> None:
        self.cj = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cj))
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "application/json,*/*",
        }
        self.crumb = self._init_crumb()

    def _init_crumb(self) -> str:
        try:
            req = urllib.request.Request("https://fc.yahoo.com", headers=self.headers)
            with self.opener.open(req, timeout=10):
                pass
        except Exception:
            # fc.yahoo.com commonly returns 404 while setting the required session cookie
            pass
        req = urllib.request.Request("https://query2.finance.yahoo.com/v1/test/getcrumb", headers=self.headers)
        with self.opener.open(req, timeout=10) as resp:
            crumb = resp.read().decode("utf-8", errors="replace").strip()
        if not crumb:
            raise RuntimeError("Failed to obtain Yahoo Finance crumb.")
        return crumb

    def fetch_profile(self, sym: str, timeout: int = 8) -> tuple:
        encoded_crumb = urllib.parse.quote(self.crumb)
        last_status = None
        for suffix in (".NS", ".BO"):
            ticker = urllib.parse.quote(f"{sym}{suffix}")
            url = (
                f"https://query2.finance.yahoo.com/v10/finance/quoteSummary/{ticker}"
                f"?modules=assetProfile&crumb={encoded_crumb}"
            )
            try:
                req = urllib.request.Request(url, headers=self.headers)
                with self.opener.open(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                res = data.get("quoteSummary", {}).get("result") or []
                if not res:
                    continue
                prof = res[0].get("assetProfile") or {}
                yf_sec = prof.get("sector") or ""
                yf_ind = prof.get("industry") or ""
                if yf_sec or yf_ind:
                    return sym, _map_yahoo_sector_industry(yf_sec, yf_ind), "ok"
            except urllib.error.HTTPError as he:
                last_status = he.code
                if he.code in (401, 429):
                    return sym, (None, None, None), f"http_{he.code}"
                continue
            except Exception:
                continue
        if last_status in (401, 429):
            return sym, (None, None, None), f"http_{last_status}"
        return sym, (None, None, None), "miss"


def backfill_missing_via_yahoo(
    db_path: Path = DB_PATH,
    workers: int = 8,
    batch_commit: int = 100,
) -> dict:
    db_path = Path(db_path)
    conn = sqlite3.connect(str(db_path))
    try:
        _ensure_sector_columns(conn)
        rows = conn.execute(
            """
            WITH mapped AS (
                SELECT UPPER(TRIM(SYMBOL)) AS sym
                FROM STOCK_DETAILS
                WHERE SECTOR IS NOT NULL AND SECTOR != ''
                GROUP BY UPPER(TRIM(SYMBOL))
            ),
            needed AS (
                SELECT UPPER(TRIM(SYMBOL)) AS sym
                FROM STOCK_DETAILS
                WHERE UPPER(TRIM(EXCHANGE)) != 'BSE'
                UNION
                SELECT UPPER(TRIM(SYMBOL)) AS sym FROM STOCK_PRICES
                UNION
                SELECT UPPER(TRIM(Symbol)) AS sym FROM SIGNAL_RETURNS
            )
            SELECT n.sym FROM needed n
            LEFT JOIN mapped m ON n.sym = m.sym
            WHERE m.sym IS NULL AND n.sym != ''
            ORDER BY n.sym
            """
        ).fetchall()
        targets = [r[0] for r in rows]
        print(f"Blank NSE/tracked symbols to fetch via Yahoo quoteSummary: {len(targets)}")
        if not targets:
            return {"targets": 0, "ok": 0, "miss": 0, "throttled": 0}

        sess = _YahooCrumbSession()
        print("Yahoo crumb session initialized.")

        ok_cnt = 0
        miss_cnt = 0
        throttle_cnt = 0
        pending = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(sess.fetch_profile, sym) for sym in targets]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                sym, (sec, ind, pi), status = fut.result()
                if status == "ok" and (sec or ind):
                    ok_cnt += 1
                    pending.append((sec, ind, pi, sym))
                elif status in ("http_401", "http_429"):
                    throttle_cnt += 1
                else:
                    miss_cnt += 1

                if len(pending) >= batch_commit:
                    conn.executemany(
                        """
                        UPDATE STOCK_DETAILS
                        SET SECTOR = COALESCE(?, SECTOR),
                            INDUSTRY = COALESCE(?, INDUSTRY),
                            PULSE_INDEX = COALESCE(?, PULSE_INDEX)
                        WHERE UPPER(TRIM(SYMBOL)) = ?
                        """,
                        pending,
                    )
                    conn.commit()
                    pending.clear()
                if i % 250 == 0 or i == len(targets):
                    print(
                        f"  progress {i}/{len(targets)} | ok={ok_cnt}, miss={miss_cnt}, throttled={throttle_cnt}"
                    )

        if pending:
            conn.executemany(
                """
                UPDATE STOCK_DETAILS
                SET SECTOR = COALESCE(?, SECTOR),
                    INDUSTRY = COALESCE(?, INDUSTRY),
                    PULSE_INDEX = COALESCE(?, PULSE_INDEX)
                WHERE UPPER(TRIM(SYMBOL)) = ?
                """,
                pending,
            )
            conn.commit()

        for label, q in [
            ("STOCK_DETAILS (NSE/BOTH)", "SELECT COUNT(DISTINCT UPPER(TRIM(SYMBOL))), COUNT(DISTINCT CASE WHEN SECTOR IS NOT NULL AND SECTOR!='' THEN UPPER(TRIM(SYMBOL)) END) FROM STOCK_DETAILS WHERE UPPER(TRIM(EXCHANGE)) != 'BSE'"),
            ("STOCK_PRICES", "SELECT COUNT(DISTINCT UPPER(TRIM(p.SYMBOL))), COUNT(DISTINCT CASE WHEN d.SECTOR IS NOT NULL AND d.SECTOR!='' THEN UPPER(TRIM(p.SYMBOL)) END) FROM STOCK_PRICES p LEFT JOIN (SELECT UPPER(TRIM(SYMBOL)) sym, MAX(SECTOR) SECTOR FROM STOCK_DETAILS GROUP BY UPPER(TRIM(SYMBOL))) d ON UPPER(TRIM(p.SYMBOL))=d.sym"),
            ("SIGNAL_RECOMMENDATIONS", "SELECT COUNT(DISTINCT UPPER(TRIM(r.Symbol))), COUNT(DISTINCT CASE WHEN d.SECTOR IS NOT NULL AND d.SECTOR!='' THEN UPPER(TRIM(r.Symbol)) END) FROM SIGNAL_RECOMMENDATIONS r LEFT JOIN (SELECT UPPER(TRIM(SYMBOL)) sym, MAX(SECTOR) SECTOR FROM STOCK_DETAILS GROUP BY UPPER(TRIM(SYMBOL))) d ON UPPER(TRIM(r.Symbol))=d.sym"),
            ("SIGNAL_RETURNS (2022+)", "SELECT COUNT(DISTINCT UPPER(TRIM(r.Symbol))), COUNT(DISTINCT CASE WHEN d.SECTOR IS NOT NULL AND d.SECTOR!='' THEN UPPER(TRIM(r.Symbol)) END) FROM SIGNAL_RETURNS r LEFT JOIN (SELECT UPPER(TRIM(SYMBOL)) sym, MAX(SECTOR) SECTOR FROM STOCK_DETAILS GROUP BY UPPER(TRIM(SYMBOL))) d ON UPPER(TRIM(r.Symbol))=d.sym"),
        ]:
            tot, pop = conn.execute(q).fetchone()
            print(f"Coverage {label:25s}: {pop}/{tot} ({pop/max(1,tot)*100:.1f}%)")

        return {"targets": len(targets), "ok": ok_cnt, "miss": miss_cnt, "throttled": throttle_cnt}
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill SECTOR/INDUSTRY/PULSE_INDEX on STOCK_DETAILS")
    parser.add_argument("--db", default=str(DB_PATH))
    parser.add_argument("--fill-missing", action="store_true", help="Fill remaining blank NSE/tracked symbols via Yahoo Finance")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.fill_missing:
        backfill_missing_via_yahoo(Path(args.db), workers=args.workers)
    else:
        backfill_stock_sectors(Path(args.db))


if __name__ == "__main__":
    main()
