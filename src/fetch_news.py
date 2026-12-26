"""Free, zero-DB-bloat Indian market news & NSE corporate filings aggregator.

Uses Python standard library only so GitHub Actions requires zero ``pip install``.
Reads ``data/stocks.db`` strictly in read-only mode (never modifies ``stocks.db``)
and writes ``docs/data/web_news.json`` with rolling history, Pulse-style
deduplication, entity/sector matching, catalyst tagging, and 48h trending chips.
"""

from __future__ import annotations

import concurrent.futures
import csv
import gzip
import hashlib
import html
import http.cookiejar
import io
import json
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "stocks.db"
OUT_PATH = ROOT_DIR / "docs" / "data" / "web_news.json"

IST = timezone(timedelta(hours=5, minutes=30))
MAX_AGE_DAYS = 90
MAX_ITEMS = 3000
MAX_SUMMARY_LEN = 180
MAX_ALSO_SOURCES = 3
MAX_NSE_FILINGS_PER_RUN = 150
DEDUPE_JACCARD_THRESHOLD = 0.60
DEDUPE_WINDOW_HOURS = 72
FETCH_TIMEOUT_SEC = 10
TRENDING_WINDOW_HOURS = 48
TRENDING_LIMIT = 10

NSE_RSS_URL = "https://nsearchives.nseindia.com/content/RSS/Online_announcements.xml"
NSE_RSS_URLS: list[tuple[str, str]] = [
    ("announcement", NSE_RSS_URL),
    ("action", "https://nsearchives.nseindia.com/content/RSS/Corporate_action.xml"),
    ("results", "https://nsearchives.nseindia.com/content/RSS/Financial_Results.xml"),
    ("board", "https://nsearchives.nseindia.com/content/RSS/Board_Meetings.xml"),
]

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

RSS_FEEDS: list[tuple[str, str]] = [
    ("Economic Times", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"),
    ("Economic Times", "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms"),
    ("LiveMint", "https://www.livemint.com/rss/markets"),
    ("LiveMint", "https://www.livemint.com/rss/companies"),
    ("Moneycontrol", "https://www.moneycontrol.com/rss/marketreports.xml"),
    ("Moneycontrol", "https://www.moneycontrol.com/rss/latestnews.xml"),
    ("Business Standard", "https://www.business-standard.com/rss/markets-106.rss"),
    ("Financial Express", "https://www.financialexpress.com/market/feed/"),
    ("BusinessLine", "https://www.thehindubusinessline.com/markets/feeder/default.rss"),
    (
        "Google News Top",
        "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-IN&gl=IN&ceid=IN:en",
    ),
    (
        "Google News",
        "https://news.google.com/rss/search?q=(NSE+OR+BSE+OR+Nifty+OR+Sensex)+stocks+India&hl=en-IN&gl=IN&ceid=IN:en",
    ),
    (
        "Google News",
        "https://news.google.com/rss/search?q=(%22Vijay+Kedia%22+OR+%22Ashish+Kacholia%22+OR+%22Mukul+Agrawal%22+OR+%22Dolly+Khanna%22+OR+%22Madhusudan+Kela%22+OR+%22Sunil+Singhania%22+OR+%22Rekha+Jhunjhunwala%22)+stake+India&hl=en-IN&gl=IN&ceid=IN:en",
    ),
]

NSE_BULK_URL = "https://nsearchives.nseindia.com/content/equities/bulk.csv"

SUPERSTAR_RE = re.compile(
    r"\b(vijay\s+kedia|vijay\s+kishanlal\s+kedia|kedia\s+securities|ashish\s+kacholia|"
    r"mukul\s+agrawal|mukul\s+mahavir|dolly\s+khanna|rekha\s+jhunjhunwala|"
    r"rare\s+enterprises|madhusudan\s+kela|ramesh\s+damani|radhakishan\s+damani|"
    r"bright\s+star|sunil\s+singhania|abakkus|porinju|equity\s+intelligence|"
    r"nemish\s+shah|enam|anil\s+kumar\s+goel|akash\s+bhanshali|dipan\s+mehta|"
    r"shankar\s+sharma|vikas\s+khemani|carnelian|sanjay\s+dangi|atim\s+kabra)\b",
    re.I,
)

INSTITUTION_RE = re.compile(
    r"\b(mutual\s+fund|asset\s+management|insurance|life|pension|sovereign|"
    r"abu\s+dhabi\s+investment|government\s+of\s+singapore|goldman|morgan\s+stanley|"
    r"bofa|citigroup|ubs|nomura|clsa|societe\s+generale|bnp\s+paribas|hsbc|"
    r"jpmorgan|fidelity|vanguard|blackrock|smallcap\s+world|malabar|helios|"
    r"marcellus|quant|ppfas|whiteoak|nippon|hdfc|icici|sbi|kotak|axis|mirae|"
    r"motilal|aditya\s+birla|tata\s+aia|bajaj\s+allianz|acorn|fund)\b",
    re.I,
)

# Short / common English words that must NOT match as bare uppercase/word tokens.
# They may still match via cleaned full company name or explicit NSE:SYM / (SYM).
AMBIGUOUS_SYMBOLS: set[str] = {
    "OIL", "YES", "IDEA", "MAX", "ALL", "IT", "SUN", "GOLD", "BANK", "INDIA",
    "POWER", "STEEL", "GAS", "NEW", "BEST", "CARE", "FINE", "STAR", "WEST",
    "EAST", "TIME", "LIFE", "AUTO", "DATA", "NET", "ONE", "GET", "CAN", "MAN",
    "RED", "TOP", "BIG", "KEY", "WIN", "WAY", "NOW", "PAY", "SET", "BUY", "AIR",
    "ACE", "AGE", "ART", "CAP", "CUP", "EYE", "FIT", "FUN", "HIT", "ICE", "JOB",
    "LAB", "LAW", "LOW", "MAP", "MIX", "NXT", "OPT", "PRO", "RUN", "SEA", "SKY",
    "TAX", "TIP", "TRY", "USE", "VAN", "WAR", "ZEN", "HEAL", "HOME", "CASH",
    "RATE", "HOLD", "INFO", "TECH", "SAFE", "PURE", "REAL", "FAST", "FIRST",
    "GLOBAL", "GROUP", "CORP", "OPEN", "PLUS", "BLUE", "GREEN", "PRIME", "SMART",
    "SUPER", "VALUE", "TRUST", "SHARE", "POINT", "INDEX", "METRO", "FOCUS",
    "DELTA", "SIGMA", "ALPHA", "OMEGA", "UNITY", "SOLAR", "AGRO", "CHEM", "FOOD",
    "TEXT", "PORT", "SHIP", "RAIL", "ROAD", "CITY", "TOWN", "LAND", "PARK",
    "LINK", "LINE", "NEXT", "CORE", "EDGE", "FLOW", "WAVE", "ZONE", "PLAN",
    "VIEW", "SITE", "POST", "NEWS", "MAIL", "CODE", "APPS", "DOCS", "LIVE",
    "NSE", "BSE", "RBI", "SEBI", "NIFTY", "SENSEX", "DOLLAR", "RUPEE", "MARKET", "MARKETS",
}

EXCLUDED_ENTITY_SYMBOLS: set[str] = {"NSE", "BSE"}

NON_EQUITY_SYM_RE = re.compile(r"(?:-RE\d*|-PP\d*|PP|DVR)$", re.I)

BAD_CLEAN_NAMES: set[str] = {
    "MARKET", "MARKETS", "DOLLAR", "RUPEE", "STOCK", "STOCKS", "EXCHANGE",
    "DEFENCE", "DEFENSE", "BANKING", "METALS", "METAL", "PHARMA", "MEDIA",
    "REALTY", "HEALTH", "HEALTHCARE", "SILVER", "NATIONAL", "GENERAL", "FEDERAL",
    "CENTRAL", "UNION", "UNITED", "ROYAL", "ULTRA", "METRO", "NORTH", "SOUTH",
    "ORIENT", "INFORMED", "SHELTER", "FUTURE", "SUPREME", "FRONTLINE", "FUSION",
    "PERSISTENT", "ACTION", "ACTIVE", "ADVANCE", "ANGEL", "CHOICE", "CROWN",
    "CRYSTAL", "DIAMOND", "DYNAMIC", "ELITE", "EMPIRE", "EQUITY", "EXCEL",
    "FORTUNE", "GALAXY", "GOLDEN", "GRAND", "HERITAGE", "HORIZON", "IDEAL",
    "IMPERIAL", "MODERN", "NATURAL", "NOBLE", "PIONEER", "PLATINUM", "PRECISION",
    "QUANTUM", "RELIABLE", "SPECTRUM", "SUMMIT", "SYNERGY", "TARGET", "UNIQUE",
    "UNIVERSAL", "VICTORY", "VISION", "SOLAR", "PRESTIGE", "MARATHON", "EMERALD",
    "CUPID", "BLISS",
}

COMPANY_SUFFIX_RE = re.compile(
    r"\b(LIMITED|LTD|PRIVATE|PVT|INCORPORATED|INC|CORP|CORPORATION|COMPANY|CO|PLC|LLP)\.?\b",
    re.IGNORECASE,
)

BROKERAGE_QUOTE_RE = re.compile(
    r"\b(?:motilal\s+oswal|icici\s+direct|icici\s+securities|hdfc\s+securities|"
    r"kotak\s+securities|axis\s+securities|jm\s+financial|emkay|jefferies|nomura|"
    r"clsa|morgan\s+stanley|goldman\s+sachs|bofa|macquarie|bernstein|nuvama|"
    r"elara|prabhudas\s+lilladher|sharekhan|anand\s+rathi|geojit|religare)\b"
    r"(?:\s+(?:sees?|says?|said|expects?|estimates?|projects?|forecasts?|"
    r"upgrades?|downgrades?|maintains?|retains?|initiates?|reiterates?|"
    r"recommends?|picks?|bets?|betting|bullish|bearish|target|tp|preview|"
    r"report|note|cuts?|hikes?|raises?)|\s+is\s+(?:betting|bullish|bearish))",
    re.I,
)

NOISE_TOKENS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "as", "is", "are", "was", "were", "be", "been", "being", "and", "or", "but",
    "after", "before", "amid", "over", "into", "up", "down", "out", "new",
    "rs", "cr", "crore", "crores", "lakh", "pct", "percent", "share", "shares",
    "stock", "stocks", "ltd", "limited", "india", "indian", "nse", "bse",
    "today", "says", "said", "report", "reports", "update", "updates", "market",
    "markets", "live", "news", "here", "why", "how", "what", "will", "may",
}

SECTOR_KEYWORDS: list[tuple[str, re.Pattern[str]]] = [
    ("IT", re.compile(r"\b(it sector|it stocks|software|infosys|tcs|wipro|hcl tech|tech mahindra|ltimindtree|saas|ai deal)\b", re.I)),
    ("Banking", re.compile(r"\b(nifty bank|bank nifty|banking|private bank|rbi|repo rate|npa|net interest)\b", re.I)),
    ("PSU Bank", re.compile(r"\b(psu bank|public sector bank|sbi|pnb|bank of baroda|canara bank|union bank)\b", re.I)),
    ("Pharma", re.compile(r"\b(pharma|usfda|fda approval|anda|drug|healthcare|hospital|api maker)\b", re.I)),
    ("Auto", re.compile(r"\b(auto sector|auto stocks|passenger vehicle|ev sales|two-wheeler|tractor|automaker|auto sales)\b", re.I)),
    ("FMCG", re.compile(r"\b(fmcg|consumer staples|rural demand|hul|itc|nestle|dabur|britannia)\b", re.I)),
    ("Metal", re.compile(r"\b(metal stocks|nifty metal|steel|aluminium|copper|zinc|iron ore|mining)\b", re.I)),
    ("Energy", re.compile(r"\b(oil & gas|crude oil|refining|natural gas|renewable|solar power|ongc|bpcl|ioc|hpcl)\b", re.I)),
    ("Realty", re.compile(r"\b(realty|real estate|pre-sales|housing|dlf|oberoi realty|godrej properties)\b", re.I)),
    ("Infra", re.compile(r"\b(infrastructure|highway|nhai|epc order|capex|railway|metro rail|construction)\b", re.I)),
    ("Defence", re.compile(r"\b(defence|defense|hal|bel|mazagon|cochin shipyard|aerospace|missile)\b", re.I)),
    ("Media", re.compile(r"\b(media stocks|broadcasting|zee|pvr|inox|sun tv|advertising)\b", re.I)),
    ("Financial Services", re.compile(r"\b(nbfc|insurance|amc|mutual fund|broking|finserv|lender|microfinance)\b", re.I)),
]

CATALYST_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "RESULTS",
        re.compile(
            r"\b(q[1-4]\s*fy\d{2}|quarterly results?|financial results?|earnings?|"
            r"net profit|pat\s*(rises|jumps|falls|surges|slips|drops|up|down)|"
            r"ebitda|revenue (rises|jumps|falls|surges|grows)|yoy|beats? estimates?)\b",
            re.I,
        ),
    ),
    (
        "ORDER",
        re.compile(
            r"\b(order win|wins? order|bags? (?:rs|order|contract|deal|project)|"
            r"secures? (?:order|contract)|new order|work order|letter of award|\bloa\b|"
            r"awarded contract|defence order|epc contract|export order|project win|commissioning)\b",
            re.I,
        ),
    ),
    (
        "DIVIDEND",
        re.compile(
            r"\b(dividend|interim dividend|final dividend|special dividend|"
            r"stock split|sub-?division|bonus (?:share|issue)|buyback|record date|ex-?date)\b",
            re.I,
        ),
    ),
    (
        "DEAL",
        re.compile(
            r"\b(bulk deal|block deal|stake sale|acquires?|acquisition|merger|"
            r"amalgamation|demerger|joint venture|\bjv\b|preferential issue|"
            r"\bqip\b|fundraise|fund raising|open offer|promoter (?:buys?|sells?|stake)|"
            r"stake buy|(?:buys?|sells?) \d+(?:\.\d+)?% stake)\b",
            re.I,
        ),
    ),
    (
        "RISK",
        re.compile(
            r"\b(resign(?:s|ation|ed)?|sebi (?:order|notice|ban|probe|penalty|fine|action)|"
            r"penalty|show cause|fraud|default|downgrade|usfda (?:observation|warning|form 483)|"
            r"tax notice|gst notice|ed raid|cbi|insolvency|nclt|litigation|pledge|"
            r"warning letter|halt|shutdown|fire at)\b",
            re.I,
        ),
    ),
]

RESULTS_EXCLUDE_RE = re.compile(
    r"\b(results?\s+preview|earnings?\s+preview|newspaper\s+publication|"
    r"copy\s+of\s+newspaper|trading\s+window|insider\s+trading|"
    r"beyond\s+(?:financial|quarterly)\s+results?)\b",
    re.I,
)

RISK_POLICY_RE = re.compile(
    r"\bsebi\s+(?:proposes?|plans?|mulls?|considers?|consultation\s+paper|"
    r"circular|framework|norms?)\b",
    re.I,
)

NSE_KEEP_RE = re.compile(
    r"\b(financial results?|outcome of board meeting|order|contract|award|"
    r"dividend|bonus|split|sub-?division|buyback|acquisition|merger|amalgamation|"
    r"demerger|joint venture|qip|preferential|fund raising|rights issue|"
    r"resignation|appointment|change in management|credit rating|expansion|"
    r"commissioning|commercial production|investor presentation|earning|"
    r"press release|media release|bulk deal|block deal|clarification|sebi|"
    r"penalty|litigation|order book|mou|agreement)\b",
    re.I,
)

NSE_DROP_RE = re.compile(
    r"\b(loss of share certificate|duplicate share certificate|trading window|"
    r"closure of trading window|newspaper publication|copy of newspaper|"
    r"publication of|intimation under regulation 39|esop|allotment of equity shares under esop|"
    r"intimation of schedule of analyst|analyst/institutional investor meet|"
    r"postal ballot|scrutinizer|voting results|annual general meeting notice|"
    r"certificate under regulation 74|reconciliation of share capital)\b",
    re.I,
)


def strip_html(raw: str | None) -> str:
    if not raw:
        return ""
    text = html.unescape(str(raw))
    text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def truncate_summary(text: str, max_len: int = MAX_SUMMARY_LEN) -> str:
    cleaned = strip_html(text)
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{cut}…" if cut else cleaned[: max_len - 1] + "…"


def canonical_url(url: str | None) -> str:
    if not url:
        return ""
    u = str(url).strip()
    try:
        parsed = urllib.parse.urlsplit(u)
        q_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
        filtered = [
            (k, v)
            for k, v in q_pairs
            if not k.lower().startswith("utm_")
            and k.lower() not in {"fbclid", "gclid", "ref", "oc", "source"}
        ]
        query = urllib.parse.urlencode(filtered)
        return urllib.parse.urlunsplit(
            (parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), query, "")
        )
    except Exception:
        return u


def make_item_id(url: str, title: str) -> str:
    seed = f"{canonical_url(url)}|{normalize_headline(title)}"
    return hashlib.sha1(seed.encode("utf-8", errors="ignore")).hexdigest()[:10]


def normalize_headline(title: str) -> str:
    t = strip_html(title).lower()
    # Remove trailing source attribution like " - Economic Times" or " | LiveMint"
    t = re.sub(r"\s+[-|–—]\s+[a-z0-9 .&']{2,35}$", "", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def normalize_filing_event(title: str) -> str:
    """Normalize NSE filing event text by stripping symbol/company prefix and XBRL/PDF suffix."""
    raw = strip_html(title)
    if ":" in raw:
        _, rhs = raw.split(":", 1)
        if rhs.strip():
            raw = rhs.strip()
    raw = re.sub(r"[\s\-–—]+(?:xbrl|pdf)\b\s*$", "", raw, flags=re.I)
    return normalize_headline(raw)


def headline_tokens(title: str) -> set[str]:
    norm = normalize_headline(title)
    return {tok for tok in norm.split() if len(tok) >= 2 and tok not in NOISE_TOKENS}


def token_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def token_overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def parse_pub_datetime(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(IST)
    s = str(raw).strip()
    try:
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(IST)
    except Exception:
        pass
    for fmt in (
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
        "%d-%b-%Y %H:%M:%S",
        "%d-%b-%Y",
        "%Y-%m-%d",
    ):
        try:
            dt = datetime.strptime(s, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=IST)
            return dt.astimezone(IST)
        except ValueError:
            continue
    return datetime.now(IST)


def format_ist_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)
    return dt.astimezone(IST).replace(microsecond=0).isoformat()


def _http_get_bytes(url: str, headers: dict[str, str] | None = None, timeout: int = FETCH_TIMEOUT_SEC) -> bytes:
    hdrs = {
        "User-Agent": BROWSER_UA,
        "Accept": "application/rss+xml, application/xml, text/xml, application/json, */*",
        "Accept-Language": "en-IN,en-US;q=0.9,en;q=0.8",
        "Accept-Encoding": "gzip",
    }
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
        if resp.headers.get("Content-Encoding", "").lower() == "gzip":
            data = gzip.decompress(data)
        return data


def _local_name(tag: str) -> str:
    return tag.split("}", 1)[-1].lower() if "}" in tag else tag.lower()


GENERIC_NSE_SUBJECTS: set[str] = {
    "general updates",
    "updates",
    "press release",
    "media release",
    "outcome of board meeting",
    "intimation",
    "clarification",
    "disclosure",
}


def _parse_xml_bytes(xml_bytes: bytes) -> ET.Element:
    """Parse XML bytes, sanitizing control chars and bare ampersands on retry."""
    try:
        return ET.fromstring(xml_bytes)
    except ET.ParseError:
        cleaned = re.sub(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]", b"", xml_bytes)
        cleaned = re.sub(
            rb"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)",
            b"&amp;",
            cleaned,
        )
        return ET.fromstring(cleaned)


def _extract_nse_event_phrase(body: str, subject: str) -> str:
    """Pull a concise event phrase from boilerplate NSE announcement text."""
    subj = (subject or "").strip()
    if subj and subj.lower() not in GENERIC_NSE_SUBJECTS:
        return subj

    txt = strip_html(body)
    if not txt:
        return subj

    quoted = re.search(r"""titled\s+["'“]([^"'”]{10,120})["'”]""", txt, flags=re.I)
    if quoted:
        return quoted.group(1).strip().rstrip(".,;")

    stripped = re.sub(
        r"^.+?\bhas informed the Exchange\s+(?:that|regarding|about)\s+"
        r"(?:a\s+(?:press|media)\s+release\s+(?:dated\s+[^,]+,?\s*)?(?:titled\s*)?|the\s+|that\s+)?",
        "",
        txt,
        flags=re.I,
    ).strip()
    stripped = re.sub(r"^regarding\s+", "", stripped, flags=re.I).strip()
    # Take first crisp sentence/clause
    first_clause = re.split(r"(?<=[.!?])\s+|\s+-\s+", stripped, maxsplit=1)[0].strip().rstrip(".,;")
    if len(first_clause) > 105:
        first_clause = first_clause[:104].rsplit(" ", 1)[0].rstrip(" ,;:-") + "…"
    return first_clause if len(first_clause) >= 12 else subj


def parse_rss_xml(xml_bytes: bytes, default_source: str) -> list[dict[str, Any]]:
    """Parse RSS 2.0 or Atom XML bytes into raw news item dicts."""
    if not xml_bytes:
        return []
    root = _parse_xml_bytes(xml_bytes)

    items: list[dict[str, Any]] = []
    root_tag = _local_name(root.tag)

    # RSS 2.0 (<rss><channel><item>)
    if root_tag in {"rss", "rdf"} or root.find(".//item") is not None:
        for node in root.iter():
            if _local_name(node.tag) != "item":
                continue
            title = ""
            link = ""
            desc = ""
            pub = ""
            source = default_source
            for child in node:
                cname = _local_name(child.tag)
                ctext = (child.text or "").strip()
                if cname == "title" and not title:
                    title = ctext
                elif cname == "link" and not link:
                    link = ctext
                elif cname in {"description", "encoded"} and not desc:
                    desc = ctext
                elif cname in {"pubdate", "date", "updated"} and not pub:
                    pub = ctext
                elif cname == "source" and ctext:
                    source = ctext
            title_clean = strip_html(title)
            if not title_clean or not link:
                continue
            # Strip trailing " - Source Name" appended by Google News RSS
            if default_source == "Google News" and source and title_clean.endswith(f" - {source}"):
                title_clean = title_clean[: -(len(source) + 3)].strip()
            dt = parse_pub_datetime(pub)
            summary = truncate_summary(desc)
            if summary.lower() == title_clean.lower() or (
                default_source == "Google News" and summary.startswith(title_clean[:40])
            ):
                summary = ""
            items.append(
                {
                    "t": title_clean,
                    "d": summary,
                    "u": link,
                    "s": source,
                    "p": format_ist_iso(dt),
                    "k": "news",
                }
            )
        return items

    # Atom (<feed><entry>)
    if root_tag == "feed":
        for node in root:
            if _local_name(node.tag) != "entry":
                continue
            title = ""
            link = ""
            desc = ""
            pub = ""
            for child in node:
                cname = _local_name(child.tag)
                ctext = (child.text or "").strip()
                if cname == "title" and not title:
                    title = ctext
                elif cname == "link" and not link:
                    href = child.attrib.get("href", "").strip()
                    rel = child.attrib.get("rel", "alternate").lower()
                    if href and rel in {"alternate", ""}:
                        link = href
                elif cname in {"summary", "content"} and not desc:
                    desc = ctext
                elif cname in {"published", "updated"} and not pub:
                    pub = ctext
            title_clean = strip_html(title)
            if not title_clean or not link:
                continue
            dt = parse_pub_datetime(pub)
            items.append(
                {
                    "t": title_clean,
                    "d": truncate_summary(desc),
                    "u": link,
                    "s": default_source,
                    "p": format_ist_iso(dt),
                    "k": "news",
                }
            )
    return items


def parse_nse_announcements(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter and normalize NSE corporate announcement JSON records."""
    items: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        sym = str(rec.get("symbol") or "").strip().upper()
        desc = strip_html(rec.get("desc") or "")
        att = strip_html(rec.get("attchmntText") or "")
        combined = f"{desc} {att}".strip()
        if not sym or not combined:
            continue
        # Drop boilerplate low-signal filings
        if NSE_DROP_RE.search(combined) and not re.search(r"\b(financial results?|earnings?|order|dividend)\b", combined, re.I):
            continue
        if not NSE_KEEP_RE.search(combined):
            continue

        company = strip_html(rec.get("sm_name") or "").strip()
        title_prefix = f"{sym}: {desc}" if desc else sym
        if company and len(title_prefix) < 42:
            title_prefix = f"{sym} ({company}): {desc}" if desc else f"{sym} ({company})"
        if att and len(title_prefix) < 60:
            short_att = att[:100].rsplit(" ", 1)[0] if len(att) > 100 else att
            headline = f"{title_prefix} — {short_att}"
        else:
            headline = title_prefix

        file_url = str(rec.get("attchmntFile") or "").strip()
        if not file_url:
            file_url = f"https://www.nseindia.com/get-quotes/equity?symbol={urllib.parse.quote(sym)}"
        pub_raw = rec.get("an_dt") or rec.get("exchdisstime") or ""
        dt = parse_pub_datetime(pub_raw)
        items.append(
            {
                "t": truncate_summary(headline, 140),
                "d": truncate_summary(att, MAX_SUMMARY_LEN),
                "u": file_url,
                "s": "NSE Filing",
                "p": format_ist_iso(dt),
                "k": "filing",
                "_seed_syms": [sym],
            }
        )
    return items


def _extract_pipe_field(text: str, field_name: str) -> str:
    m = re.search(rf"(?:^|\|)\s*{re.escape(field_name)}\s*:\s*([^|]+)", text, flags=re.I)
    return m.group(1).strip() if m else ""


def parse_nse_rss_xml(
    xml_bytes: bytes,
    stocks: dict[str, dict[str, str]] | None = None,
    feed_kind: str = "announcement",
) -> list[dict[str, Any]]:
    """Parse NSE's official RSS feeds into filing items."""
    if not xml_bytes:
        return []
    root = _parse_xml_bytes(xml_bytes)

    items: list[dict[str, Any]] = []
    for node in root.iter():
        if _local_name(node.tag) != "item":
            continue
        title = ""
        link = ""
        desc = ""
        pub = ""
        for child in node:
            cname = _local_name(child.tag)
            ctext = (child.text or "").strip()
            if cname == "title" and not title:
                title = ctext
            elif cname == "link" and not link:
                link = ctext
            elif cname in {"description", "encoded"} and not desc:
                desc = ctext
            elif cname in {"pubdate", "date", "updated"} and not pub:
                pub = ctext

        company = strip_html(title)
        raw_desc = strip_html(desc)
        if not company and not raw_desc:
            continue

        # Normalize .in archive host to .com
        if link.startswith("https://nsearchives.nseindia.in/"):
            link = link.replace("https://nsearchives.nseindia.in/", "https://nsearchives.nseindia.com/", 1)
        elif link.startswith("http://nsearchives.nseindia.in/"):
            link = link.replace("http://nsearchives.nseindia.in/", "https://nsearchives.nseindia.com/", 1)

        if feed_kind == "action":
            purpose = _extract_pipe_field(raw_desc, "PURPOSE")
            if not purpose:
                continue
            headline = f"{company}: {purpose}" if company else purpose
            if not link:
                link = "https://www.nseindia.com/companies-listing/corporate-filings-actions"
            dt = parse_pub_datetime(pub)
            items.append(
                {
                    "t": truncate_summary(headline, 140),
                    "d": truncate_summary(raw_desc.replace("|", " · "), MAX_SUMMARY_LEN),
                    "u": link,
                    "s": "NSE Filing",
                    "p": format_ist_iso(dt),
                    "k": "filing",
                }
            )
            continue

        if feed_kind == "results":
            rel_to = _extract_pipe_field(raw_desc, "RELATING TO") or "Quarterly"
            headline = f"{company}: Financial Results ({rel_to})" if company else f"Financial Results ({rel_to})"
            if not link:
                link = "https://www.nseindia.com/companies-listing/corporate-filings-financial-results"
            dt = parse_pub_datetime(pub)
            items.append(
                {
                    "t": truncate_summary(headline, 140),
                    "d": truncate_summary(raw_desc.replace("|", " · "), MAX_SUMMARY_LEN),
                    "u": link,
                    "s": "NSE Filing",
                    "p": format_ist_iso(dt),
                    "k": "filing",
                }
            )
            continue

        if feed_kind == "board":
            purpose = _extract_pipe_field(raw_desc, "PURPOSE") or _extract_pipe_field(raw_desc, "SUBJECT") or raw_desc
            if not purpose or (NSE_DROP_RE.search(purpose) and not NSE_KEEP_RE.search(purpose)):
                continue
            mdate = _extract_pipe_field(raw_desc, "MEETING DATE")
            headline = f"{company}: Board Meeting — {purpose}" if company else f"Board Meeting — {purpose}"
            summary_src = raw_desc.replace("|", " · ")
            if mdate and "meeting date" not in summary_src[: MAX_SUMMARY_LEN].lower():
                summary_src = f"Meeting Date: {mdate} · {summary_src}"
            if not link:
                link = "https://www.nseindia.com/companies-listing/corporate-filings-board-meetings"
            dt = parse_pub_datetime(pub)
            items.append(
                {
                    "t": truncate_summary(headline, 140),
                    "d": truncate_summary(summary_src, MAX_SUMMARY_LEN),
                    "u": link,
                    "s": "NSE Filing",
                    "p": format_ist_iso(dt),
                    "k": "filing",
                }
            )
            continue

        # Default: Online_announcements.xml
        subject = ""
        body = raw_desc
        subj_match = re.search(r"\|\s*SUBJECT:\s*(.+)$", raw_desc, flags=re.I)
        if subj_match:
            subject = subj_match.group(1).strip()
            body = raw_desc[: subj_match.start()].strip()

        combined = f"{subject} {body}".strip()
        if not combined:
            continue
        if NSE_DROP_RE.search(combined) and not re.search(
            r"\b(financial results?|earnings?|order|dividend)\b", combined, re.I
        ):
            continue
        if not NSE_KEEP_RE.search(combined):
            continue

        # Extract symbol from PDF filename prefix (e.g. /corporate/TCS_23122026120000_...)
        sym = ""
        m = re.search(r"/corporate/(?:xbrl/)?([A-Z0-9&-]+?)_\d{8,}", link, flags=re.I)
        if m:
            cand = m.group(1).upper()
            if stocks:
                if cand in stocks:
                    sym = cand
                else:
                    stripped = re.sub(r"\d+$", "", cand)
                    if stripped and stripped in stocks:
                        sym = stripped
            else:
                sym = cand

        label = sym or company
        event_phrase = _extract_nse_event_phrase(body, subject)
        if event_phrase:
            headline = f"{label}: {event_phrase}"
        else:
            short_body = body[:110].rsplit(" ", 1)[0] if len(body) > 110 else body
            headline = f"{label}: {short_body}" if label else short_body

        if not link:
            if sym:
                link = f"https://www.nseindia.com/get-quotes/equity?symbol={urllib.parse.quote(sym)}"
            else:
                link = "https://www.nseindia.com/companies-listing/corporate-filings-announcements"

        dt = parse_pub_datetime(pub)
        item: dict[str, Any] = {
            "t": truncate_summary(headline, 140),
            "d": truncate_summary(body, MAX_SUMMARY_LEN),
            "u": link,
            "s": "NSE Filing",
            "p": format_ist_iso(dt),
            "k": "filing",
        }
        if sym:
            item["_seed_syms"] = [sym]
        items.append(item)

    items.sort(key=lambda x: x.get("p", ""), reverse=True)
    return items[:MAX_NSE_FILINGS_PER_RUN]


def _clean_client_name(raw: str) -> str:
    s = re.sub(r"\s+", " ", (raw or "").strip())
    s = re.sub(
        r"\b(PRIVATE\s+LIMITED|PVT\.?\s*LTD\.?|LIMITED|LTD\.?|INDIA|COMPANY|INCORPORATED|INC\.?)\b\.?",
        "",
        s,
        flags=re.I,
    )
    s = re.sub(r"\s+", " ", s).strip(" ,.-")
    if not s:
        return (raw or "").strip().title()
    parts = []
    for tok in s.split(" "):
        if tok.upper() in {"MF", "AIA", "ICAV", "LLP", "UBS", "HSBC", "CLSA", "BNP", "HDFC", "ICICI", "SBI", "ADIA", "PPFAS", "AMC"}:
            parts.append(tok.upper())
        else:
            parts.append(tok.capitalize())
    return " ".join(parts)


def _fmt_qty(qty: float) -> str:
    if qty >= 1e7:
        return f"{qty / 1e7:.2f}Cr sh"
    if qty >= 1e5:
        return f"{qty / 1e5:.2f}L sh"
    if qty >= 1e3:
        return f"{qty / 1e3:.1f}K sh"
    return f"{int(round(qty))} sh"


def _fmt_price(px: float) -> str:
    if px >= 100:
        return f"{px:,.0f}"
    return f"{px:,.2f}"


def parse_nse_deals_csv(
    bulk_text: str,
    stocks: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Parse NSE bulk CSV into grouped 1-card-per-(date, symbol) Smart Money items."""
    raw_rows: list[dict[str, Any]] = []
    if not bulk_text:
        return []
    reader = csv.DictReader(io.StringIO(bulk_text.lstrip("\ufeff")))
    for row in reader:
        clean_row = {str(k or "").strip(): str(v or "").strip() for k, v in row.items()}
        sym = clean_row.get("Symbol", "").upper()
        client = clean_row.get("Client Name", "").strip()
        side = clean_row.get("Buy/Sell", "").upper()
        date_str = clean_row.get("Date", "").strip()
        if not sym or not client or side not in {"BUY", "SELL"} or not date_str:
            continue
        try:
            qty = float(clean_row.get("Quantity Traded", "0").replace(",", ""))
            px = float(clean_row.get("Trade Price / Wght. Avg. Price", "0").replace(",", ""))
        except ValueError:
            continue
        if qty <= 0 or px <= 0:
            continue
        raw_rows.append(
            {
                "date_str": date_str,
                "sym": sym,
                "company": clean_row.get("Security Name", "").strip(),
                "client": client,
                "side": side,
                "qty": qty,
                "px": px,
                "val_cr": (qty * px) / 1e7,
                "deal_type": "Bulk",
            }
        )

    if not raw_rows:
        return []

    # 1. Drop same-day intraday round-trips (same client both BUY and SELL on same symbol & date)
    sides_map: dict[tuple[str, str, str], set[str]] = {}
    for r in raw_rows:
        sides_map.setdefault((r["date_str"], r["sym"], r["client"].upper()), set()).add(r["side"])
    delivery = [
        r for r in raw_rows if len(sides_map[(r["date_str"], r["sym"], r["client"].upper())]) == 1
    ]

    # 2. Deduplicate identical rows
    deduped: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    for r in delivery:
        key = (r["date_str"], r["sym"], r["client"].upper(), r["side"], int(round(r["qty"])))
        if key not in deduped:
            deduped[key] = r

    # 3. Option A Smart Money filter
    kept: list[dict[str, Any]] = []
    for r in deduped.values():
        is_super = bool(SUPERSTAR_RE.search(r["client"]))
        is_inst = bool(INSTITUTION_RE.search(r["client"]))
        if is_super or (is_inst and r["val_cr"] >= 10.0) or r["val_cr"] >= 25.0:
            r["is_super"] = is_super
            kept.append(r)

    if not kept:
        return []

    # 4. Group into 1 card per (date_str, sym)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in kept:
        grouped.setdefault((r["date_str"], r["sym"]), []).append(r)

    items: list[dict[str, Any]] = []
    for (date_str, sym), rows in grouped.items():
        buys = [r for r in rows if r["side"] == "BUY"]
        sells = [r for r in rows if r["side"] == "SELL"]
        deal_label = "Bulk Deal"
        source = "NSE Bulk"
        company = rows[0]["company"] or ((stocks or {}).get(sym) or {}).get("name", "")

        def _names_summary(side_rows: list[dict[str, Any]]) -> str:
            ordered = sorted(side_rows, key=lambda x: (-int(x["is_super"]), -x["val_cr"]))
            unique: list[str] = []
            for rr in ordered:
                nm = _clean_client_name(rr["client"])
                if nm and nm not in unique:
                    unique.append(nm)
            if len(unique) <= 2:
                return ", ".join(unique)
            return f"{unique[0]}, {unique[1]} +{len(unique) - 2} more"

        if buys and not sells:
            total_val = sum(r["val_cr"] for r in buys)
            total_qty = sum(r["qty"] for r in buys)
            avg_px = sum(r["qty"] * r["px"] for r in buys) / total_qty
            names = _names_summary(buys)
            verb = "buy" if len(buys) > 1 else "buys"
            headline = f"{sym}: {names} {verb} ₹{total_val:.1f} Cr ({_fmt_qty(total_qty)} @ ₹{_fmt_price(avg_px)})"
            side_tag = "BUY"
        elif sells and not buys:
            total_val = sum(r["val_cr"] for r in sells)
            total_qty = sum(r["qty"] for r in sells)
            avg_px = sum(r["qty"] * r["px"] for r in sells) / total_qty
            names = _names_summary(sells)
            verb = "sell" if len(sells) > 1 else "sells"
            headline = f"{sym}: {names} {verb} ₹{total_val:.1f} Cr ({_fmt_qty(total_qty)} @ ₹{_fmt_price(avg_px)})"
            side_tag = "SELL"
        else:
            b_val = sum(r["val_cr"] for r in buys)
            s_val = sum(r["val_cr"] for r in sells)
            headline = f"{sym}: {_names_summary(buys)} buy ₹{b_val:.1f} Cr · {_names_summary(sells)} sell ₹{s_val:.1f} Cr"
            side_tag = "MIXED"

        summary_parts = [deal_label]
        if company:
            summary_parts.append(company)
        if len(rows) > 2:
            summary_parts.append(f"{len(rows)} deals")
        summary = " · ".join(summary_parts)

        dt = parse_pub_datetime(date_str).replace(hour=17, minute=30, second=0)
        items.append(
            {
                "t": truncate_summary(headline, 140),
                "d": truncate_summary(summary, MAX_SUMMARY_LEN),
                "u": f"https://www.nseindia.com/get-quotes/equity?symbol={urllib.parse.quote(sym)}",
                "s": source,
                "p": format_ist_iso(dt),
                "k": "filing",
                "cat": ["DEAL", "SMART_MONEY"],
                "side": side_tag,
                "_seed_syms": [sym],
            }
        )

    items.sort(key=lambda x: x.get("p", ""), reverse=True)
    return items


def fetch_nse_smart_money_deals(
    stocks: dict[str, dict[str, str]] | None = None,
    timeout: int = FETCH_TIMEOUT_SEC,
) -> list[dict[str, Any]]:
    """Fetch public NSE bulk.csv and return grouped Smart Money cards."""
    bulk_text = ""
    try:
        bulk_text = _http_get_bytes(NSE_BULK_URL, timeout=timeout).decode("utf-8", errors="ignore")
    except Exception as exc:
        print(f"[warn] NSE bulk.csv skipped: {exc}")
    return parse_nse_deals_csv(bulk_text, stocks=stocks)


def fetch_nse_announcements(
    stocks: dict[str, dict[str, str]] | None = None,
    timeout: int = FETCH_TIMEOUT_SEC,
) -> list[dict[str, Any]]:
    """Fetch latest equity corporate filings (4 official NSE RSS feeds first, JSON API fallback)."""
    combined: list[dict[str, Any]] = []
    any_feed_succeeded = False
    for kind, url in NSE_RSS_URLS:
        try:
            rss_bytes = _http_get_bytes(url, timeout=timeout)
            any_feed_succeeded = True
            combined.extend(parse_nse_rss_xml(rss_bytes, stocks=stocks, feed_kind=kind))
        except Exception as exc:
            print(f"[warn] NSE RSS ({kind}) skipped: {exc}")

    if combined:
        combined.sort(key=lambda x: x.get("p", ""), reverse=True)
        return combined[:MAX_NSE_FILINGS_PER_RUN]
    if any_feed_succeeded:
        print("[warn] NSE RSS feeds returned 0 kept filings; trying JSON API fallback.")

    # Fallback: NSE JSON API with primed session cookie
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    base_headers = {
        "User-Agent": BROWSER_UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-IN,en-US;q=0.9,en;q=0.8",
        "Accept-Encoding": "gzip",
        "Connection": "keep-alive",
    }
    try:
        req_home = urllib.request.Request("https://www.nseindia.com", headers=base_headers)
        with opener.open(req_home, timeout=timeout) as resp:
            resp.read()

        api_headers = {
            "User-Agent": BROWSER_UA,
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-IN,en-US;q=0.9,en;q=0.8",
            "Accept-Encoding": "gzip",
            "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-announcements",
        }
        api_url = "https://www.nseindia.com/api/corporate-announcements?index=equities"
        req_api = urllib.request.Request(api_url, headers=api_headers)
        with opener.open(req_api, timeout=timeout) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                raw = gzip.decompress(raw)
        data = json.loads(raw.decode("utf-8", errors="ignore"))
        if isinstance(data, list):
            return parse_nse_announcements(data)[:MAX_NSE_FILINGS_PER_RUN]
    except Exception as exc:
        print(f"[warn] NSE corporate announcements fetch skipped: {exc}")
    return []


def clean_company_name(name: str | None) -> str:
    if not name:
        return ""
    s = re.sub(r"[^A-Za-z0-9&\s]", " ", str(name).upper())
    s = COMPANY_SUFFIX_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) < 5:
        return ""
    return s


def load_reference_data(db_path: Path = DB_PATH) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Read STOCK_DETAILS and top BUY/STRONG BUY symbols in strictly read-only mode."""
    if not db_path.exists():
        print(f"[warn] Database not found at {db_path}; continuing without entity table.")
        return {}, []

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    stocks: dict[str, dict[str, str]] = {}
    top_recs: list[str] = []
    con = sqlite3.connect(uri, uri=True)
    try:
        cur = con.cursor()
        cols = {r[1] for r in cur.execute("PRAGMA table_info(STOCK_DETAILS)").fetchall()}
        sec_expr = "SECTOR" if "SECTOR" in cols else "NULL"
        pi_expr = "PULSE_INDEX" if "PULSE_INDEX" in cols else "NULL"
        name_expr = "COMPANY_NAME" if "COMPANY_NAME" in cols else ("NAME_OF_COMPANY" if "NAME_OF_COMPANY" in cols else "NULL")
        rows = cur.execute(
            f"""
            SELECT sym, name, sec, pi FROM (
                SELECT UPPER(TRIM(SYMBOL)) AS sym,
                       {name_expr} AS name,
                       {sec_expr} AS sec,
                       {pi_expr} AS pi,
                       ROW_NUMBER() OVER (
                           PARTITION BY UPPER(TRIM(SYMBOL))
                           ORDER BY UPDATE_DATE DESC,
                                    CASE WHEN {sec_expr} IS NOT NULL AND {sec_expr} != '' THEN 0 ELSE 1 END ASC,
                                    CASE UPPER(TRIM(EXCHANGE)) WHEN 'BOTH' THEN 0 WHEN 'NSE' THEN 1 ELSE 2 END ASC
                       ) AS rn
                FROM STOCK_DETAILS
                WHERE SYMBOL IS NOT NULL AND TRIM(SYMBOL) != ''
            )
            WHERE rn = 1
            """
        ).fetchall()
        for sym, name, sec, pi in rows:
            s = str(sym or "").strip().upper()
            if not s:
                continue
            stocks[s] = {
                "name": str(name or "").strip(),
                "clean_name": clean_company_name(name),
                "sec": str(sec or "").strip(),
                "pi": str(pi or "").strip(),
            }

        try:
            rec_rows = cur.execute(
                """
                SELECT UPPER(TRIM(Symbol))
                FROM SIGNAL_RECOMMENDATIONS
                WHERE Action IN ('STRONG BUY', 'BUY')
                ORDER BY
                    CASE Action WHEN 'STRONG BUY' THEN 0 ELSE 1 END ASC,
                    Confidence_Score DESC
                LIMIT 30
                """
            ).fetchall()
            seen: set[str] = set()
            for (rsym,) in rec_rows:
                if rsym and rsym not in seen:
                    seen.add(rsym)
                    top_recs.append(rsym)
        except sqlite3.Error as exc:
            print(f"[warn] SIGNAL_RECOMMENDATIONS query skipped: {exc}")
    finally:
        con.close()
    return stocks, top_recs


def build_entity_index(stocks: dict[str, dict[str, str]]) -> dict[str, Any]:
    """Build fast lookup maps for entity matching, prioritizing primary equities."""
    name_to_sym: dict[str, str] = {}
    exact_company_names: dict[str, str] = {}
    safe_symbols: set[str] = set()

    ordered_syms = sorted(
        stocks.keys(),
        key=lambda sym: (
            1 if NON_EQUITY_SYM_RE.search(sym) else 0,
            0 if (stocks[sym].get("sec") or "") else 1,
            len(sym),
            sym,
        ),
    )

    for sym in ordered_syms:
        if sym in EXCLUDED_ENTITY_SYMBOLS:
            continue
        info = stocks[sym]
        if (
            len(sym) >= 3
            and sym not in AMBIGUOUS_SYMBOLS
            and sym.isalpha()
            and not NON_EQUITY_SYM_RE.search(sym)
        ):
            safe_symbols.add(sym)

        cname = info.get("clean_name", "")
        if len(cname) >= 4:
            exact_company_names.setdefault(cname, sym)
        if len(cname) >= 5 and cname not in BAD_CLEAN_NAMES and cname not in AMBIGUOUS_SYMBOLS:
            name_to_sym.setdefault(cname, sym)
            if cname.endswith(" INDIA"):
                alias = cname[:-6].strip()
                if " " in alias and len(alias) >= 8 and alias not in BAD_CLEAN_NAMES:
                    name_to_sym.setdefault(alias, sym)

    # Group cleaned names by first token for fast scanning
    names_by_first_word: dict[str, list[tuple[str, str]]] = {}
    for cname, sym in name_to_sym.items():
        first = cname.split(" ", 1)[0]
        if len(first) >= 3:
            names_by_first_word.setdefault(first, []).append((cname, sym))
    for bucket in names_by_first_word.values():
        bucket.sort(key=lambda pair: len(pair[0]), reverse=True)
    return {
        "stocks": stocks,
        "safe_symbols": safe_symbols,
        "names_by_first_word": names_by_first_word,
        "exact_company_names": exact_company_names,
    }


def match_entities(
    title: str,
    summary: str,
    entity_index: dict[str, Any],
    seed_syms: list[str] | None = None,
    kind: str = "news",
) -> tuple[list[str], list[str]]:
    """Match NSE symbols and sectors from headline + summary."""
    stocks: dict[str, dict[str, str]] = entity_index["stocks"]
    safe_symbols: set[str] = entity_index["safe_symbols"]
    names_by_first_word: dict[str, list[tuple[str, str]]] = entity_index["names_by_first_word"]
    exact_company_names: dict[str, str] = entity_index.get("exact_company_names", {})

    matched_syms: list[str] = []
    seen_syms: set[str] = set()

    def _add_sym(s: str) -> None:
        su = s.upper().strip()
        if su and su not in EXCLUDED_ENTITY_SYMBOLS and su not in seen_syms and su in stocks:
            seen_syms.add(su)
            matched_syms.append(su)

    if seed_syms:
        for s in seed_syms:
            su = s.upper().strip()
            if su and su not in EXCLUDED_ENTITY_SYMBOLS and su not in seen_syms:
                seen_syms.add(su)
                matched_syms.append(su)

    if kind == "filing" and ":" in title:
        prefix_clean = clean_company_name(title.split(":", 1)[0])
        if prefix_clean and prefix_clean in exact_company_names:
            _add_sym(exact_company_names[prefix_clean])

    combined = f"{title} {summary}".strip()
    match_text = BROKERAGE_QUOTE_RE.sub(" ", combined) if (combined and kind == "news") else combined
    if match_text:
        # 1. Explicit NSE:SYM / (SYM) patterns (allowed even for ambiguous tickers)
        for m in re.finditer(r"(?:\bNSE:\s*|\bBSE:\s*|\()([A-Z][A-Z0-9&-]{1,14})(?:\)|\b)", match_text):
            cand = m.group(1).upper()
            if cand in stocks:
                _add_sym(cand)

        # 2. Bare uppercase non-ambiguous symbols in text (e.g. TCS, INFY, RELIANCE, HDFCBANK)
        for tok in re.findall(r"\b[A-Z][A-Z0-9]{2,14}\b", match_text):
            if tok in safe_symbols:
                _add_sym(tok)

        # 3. Cleaned company name matching (case-insensitive word-boundary match)
        norm_upper = f" {re.sub(r'[^A-Z0-9&]+', ' ', match_text.upper()).strip()} "
        words = {w for w in norm_upper.split() if len(w) >= 3}
        for w in words:
            candidates = names_by_first_word.get(w)
            if not candidates:
                continue
            for cname, sym in candidates:
                if sym in seen_syms:
                    continue
                if f" {cname} " in norm_upper:
                    _add_sym(sym)
                    if len(matched_syms) >= 8:
                        break
            if len(matched_syms) >= 8:
                break

    secs: list[str] = []
    seen_secs: set[str] = set()
    for sym in matched_syms:
        info = stocks.get(sym)
        if not info:
            continue
        sec_label = info.get("sec") or ""
        if sec_label and sec_label not in seen_secs:
            seen_secs.add(sec_label)
            secs.append(sec_label)

    # Supplement with macro/sector keyword rules when headline mentions a sector
    if combined:
        for label, pat in SECTOR_KEYWORDS:
            if label not in seen_secs and pat.search(combined):
                seen_secs.add(label)
                secs.append(label)

    return matched_syms[:8], secs[:5]


def tag_catalysts(
    title: str,
    summary: str,
    kind: str = "news",
    syms: list[str] | None = None,
) -> list[str]:
    full_text = f"{title} {summary}".strip()
    if not full_text:
        return []
    # Match stock catalyst keywords on headline only for news to avoid summary false positives
    scan_text = full_text if kind == "filing" else (title or "").strip()
    cats = [code for code, pat in CATALYST_RULES if scan_text and pat.search(scan_text)]

    if "RESULTS" in cats and RESULTS_EXCLUDE_RE.search(full_text):
        cats = [c for c in cats if c != "RESULTS"]
    if "RISK" in cats and not syms and RISK_POLICY_RE.search(full_text):
        cats = [c for c in cats if c != "RISK"]

    if syms is not None and len(syms) == 0 and kind == "news":
        cats = [c for c in cats if c == "SMART_MONEY"]

    if SUPERSTAR_RE.search(full_text) and "SMART_MONEY" not in cats:
        cats.append("SMART_MONEY")
    return cats


def build_targeted_rec_feeds(top_recs: list[str], batch_size: int = 5) -> list[tuple[str, str]]:
    feeds: list[tuple[str, str]] = []
    for i in range(0, len(top_recs), batch_size):
        chunk = top_recs[i : i + batch_size]
        if not chunk:
            continue
        query = "(" + " OR ".join(chunk) + ") stock India NSE"
        url = (
            "https://news.google.com/rss/search?"
            + urllib.parse.urlencode({"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})
        )
        feeds.append(("Google News", url))
    return feeds


POS_SENTIMENT_RE = re.compile(
    r"\b("
    r"(?:net\s+)?(?:profit|pat|ebitda|revenue|sales|income|margin)\s+(?:surges?|jumps?|soars?|rises?|climbs?|grows?|beats?|doubles?|triples?|up\s+\d)"
    r"|order\s+win|bags?\s+(?:rs|₹|\d|order|contract|project|deal)|wins?\s+(?:rs|₹|\d|order|contract|project|bid)"
    r"|letter\s+of\s+(?:award|intent)|l1\s+bidder|lowest\s+bidder"
    r"|usfda\s+(?:nod|approval|clears?|approves?)|dcgi\s+approval|regulatory\s+approval"
    r"|buyback|bonus\s+issue|special\s+dividend|stock\s+split"
    r"|upgrades?\s+to|raises?\s+target|outperform|strong\s+q[1-4]|record\s+(?:high|profit|revenue|sales)"
    r"|capacity\s+expansion|commissions?\s+new\s+plant|signs?\s+(?:mou|pact|agreement|deal)"
    r"|acquires?\s+stake|buys?\s+stake|stake\s+buy"
    r")\b",
    re.I,
)

NEG_SENTIMENT_RE = re.compile(
    r"\b("
    r"(?:net\s+)?loss\s+widens?|posts?\s+(?:net\s+)?loss|slips?\s+into\s+(?:the\s+)?red"
    r"|(?:net\s+)?(?:profit|pat|ebitda|revenue|sales|margin)\s+(?:falls?|drops?|slumps?|plunges?|tumbles?|declines?|misses?|dips?|down\s+\d|halves?)"
    r"|(?:sebi|ed|income\s+tax|it\s+dept|cbi|sfio|rbi|gst)\s+(?:raid|raids|search|penalty|fine|notice|order|ban|bars?|probe|investigation|action|show[- ]cause)"
    r"|fraud|default(?:s|ed)?|insolvency|bankruptcy|nclt|cirp|forensic\s+audit"
    r"|downgrades?\s+to|cuts?\s+target|underperform|sell\s+rating"
    r"|(?:auditor|cfo|ceo|md)\s+(?:resigns?|quits?|exits?|steps?\s+down)"
    r"|plant\s+shutdown|fire\s+at\s+plant|factory\s+fire|product\s+recall|import\s+alert|warning\s+letter|usfda\s+(?:observations?|form\s+483|warning)"
    r"|promoter\s+(?:pledge|sells?|offloads?|dumps?)|block\s+deal\s+sell|hits?\s+lower\s+circuit|tanks?\s+\d|crashes?\s+\d"
    r")\b",
    re.I,
)

MEETING_DATE_RE = re.compile(
    r"Meeting\s*Date\s*:\s*(\d{1,2}-[A-Za-z]{3}-\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})",
    re.I,
)
RESULTS_BOARD_RE = re.compile(
    r"\b(financial\s+results?|unaudited|audited\s+results?|quarterly\s+results?|earnings?)\b",
    re.I,
)


def classify_sentiment(
    headline: str,
    catalysts: list[str] | None = None,
    side: str | None = None,
) -> int:
    """Return 1 (Positive), -1 (Negative), or 0 (Neutral) from headline/catalysts/side."""
    s_side = str(side or "").strip().upper()
    if s_side == "BUY":
        return 1
    if s_side == "SELL":
        return -1

    text = str(headline or "")
    cats = set(catalysts or ())
    has_pos = bool(POS_SENTIMENT_RE.search(text))
    has_neg = bool(NEG_SENTIMENT_RE.search(text))

    if "RISK" in cats and not has_pos:
        return -1
    if "ORDER" in cats and not has_neg:
        return 1
    if has_pos and not has_neg:
        return 1
    if has_neg and not has_pos:
        return -1
    return 0


def _parse_meeting_date(date_str: str) -> datetime | None:
    raw = str(date_str or "").strip()
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=IST)
        except ValueError:
            continue
    return None


def extract_upcoming_results(
    items: list[dict[str, Any]],
    now: datetime | None = None,
    max_days: int = 45,
) -> dict[str, str]:
    """Extract {SYMBOL: 'YYYY-MM-DD'} for upcoming financial-results board meetings."""
    ref_now = now.astimezone(IST) if now else datetime.now(IST)
    today = ref_now.date()
    max_dt = today + timedelta(days=max_days)
    out: dict[str, str] = {}

    for it in items:
        if not isinstance(it, dict) or it.get("k") != "filing":
            continue
        syms = it.get("syms") or []
        if not syms:
            continue
        title = str(it.get("t") or "")
        desc = str(it.get("d") or "")
        cats = set(it.get("cat") or ())
        combined = f"{title} {desc}"
        if "RESULTS" not in cats and not RESULTS_BOARD_RE.search(combined):
            continue
        m = MEETING_DATE_RE.search(desc) or MEETING_DATE_RE.search(title)
        if not m:
            continue
        mdt = _parse_meeting_date(m.group(1))
        if not mdt:
            continue
        md = mdt.date()
        if today <= md <= max_dt:
            iso = md.strftime("%Y-%m-%d")
            for sym in syms:
                sym_u = str(sym).strip().upper()
                if not sym_u:
                    continue
                if sym_u not in out or iso < out[sym_u]:
                    out[sym_u] = iso
    return dict(sorted(out.items()))


def _fetch_single_rss(source_url: tuple[str, str]) -> list[dict[str, Any]]:
    source, url = source_url
    is_top = source == "Google News Top"
    display_source = "Google News" if is_top else source
    try:
        raw = _http_get_bytes(url, timeout=FETCH_TIMEOUT_SEC)
        parsed = parse_rss_xml(raw, display_source)
        if is_top:
            for it in parsed:
                it["tr"] = 1
        return parsed
    except Exception as exc:
        print(f"[warn] RSS skipped ({source}: {url[:60]}…): {exc}")
        return []


def finalize_item(raw: dict[str, Any], entity_index: dict[str, Any]) -> dict[str, Any]:
    title = strip_html(raw.get("t", ""))
    summary = truncate_summary(raw.get("d", ""), MAX_SUMMARY_LEN)
    url = str(raw.get("u") or "").strip()
    source = str(raw.get("s") or "News").strip()
    pub = raw.get("p") or format_ist_iso(datetime.now(IST))
    kind = "filing" if raw.get("k") == "filing" else "news"
    seed_syms = raw.get("_seed_syms") or raw.get("syms") or []

    syms, secs = match_entities(title, summary, entity_index, seed_syms=seed_syms, kind=kind)
    cat = sorted(set((raw.get("cat") or []) + tag_catalysts(title, summary, kind=kind, syms=syms)))
    also = list(raw.get("also") or [])[:MAX_ALSO_SOURCES]
    out: dict[str, Any] = {
        "id": raw.get("id") or make_item_id(url, title),
        "t": title,
        "d": summary,
        "u": url,
        "s": source,
        "p": pub,
        "k": kind,
        "syms": syms,
        "secs": secs,
        "cat": cat,
        "also": also,
    }
    if raw.get("side"):
        out["side"] = str(raw["side"])
    if raw.get("tr"):
        out["tr"] = 1
    if raw.get("sc") and int(raw["sc"]) >= 2:
        out["sc"] = int(raw["sc"])
    sent = raw.get("sent")
    if sent not in (-1, 0, 1):
        sent = classify_sentiment(title, catalysts=cat, side=out.get("side"))
    if sent in (-1, 1):
        out["sent"] = int(sent)
    return out


def merge_and_prune_news(
    existing_items: list[dict[str, Any]],
    new_items: list[dict[str, Any]],
    now: datetime | None = None,
    max_age_days: int = MAX_AGE_DAYS,
    max_items: int = MAX_ITEMS,
) -> list[dict[str, Any]]:
    """Deduplicate by canonical URL & headline token Jaccard, then prune rolling window."""
    ref_now = now.astimezone(IST) if now else datetime.now(IST)
    cutoff = ref_now - timedelta(days=max_age_days)

    combined = list(existing_items) + list(new_items)
    # Sort oldest-first so earliest/richest item becomes primary on tie, or keep richer summary
    parsed_entries: list[tuple[datetime, dict[str, Any]]] = []
    for item in combined:
        if not isinstance(item, dict) or not item.get("t") or not item.get("u"):
            continue
        dt = parse_pub_datetime(item.get("p"))
        if dt < cutoff:
            continue
        # Clamp accidental future timestamps
        if dt > ref_now + timedelta(hours=2):
            dt = ref_now
        parsed_entries.append((dt, item))

    # Prefer official filings, richer summaries, and non-XBRL titles first when deduping identical timestamps
    parsed_entries.sort(
        key=lambda pair: (
            pair[0],
            1 if pair[1].get("k") == "filing" else 0,
            len(pair[1].get("d") or ""),
            0 if "-xbrl" in str(pair[1].get("t") or "").lower() else 1,
        ),
        reverse=True,
    )

    kept: list[dict[str, Any]] = []
    kept_meta: list[tuple[datetime, set[str], str, str, str, set[str], str]] = []
    seen_keys: dict[Any, int] = {}

    for dt, item in parsed_entries:
        c_url = canonical_url(item.get("u"))
        norm_title = normalize_headline(item.get("t", ""))
        tokens = headline_tokens(item.get("t", ""))
        item_kind = item.get("k", "news")
        item_syms = set(item.get("syms") or ())
        item_source = item.get("s", "News")
        filing_event = normalize_filing_event(item.get("t", ""))
        filing_event_tokens = headline_tokens(filing_event)
        dedupe_key: Any = (c_url, norm_title) if item_kind == "filing" else c_url

        match_idx: int | None = None
        if c_url and dedupe_key in seen_keys:
            match_idx = seen_keys[dedupe_key]
        else:
            for idx, (
                k_dt,
                k_tokens,
                k_kind,
                k_norm_title,
                k_filing_event,
                k_filing_event_tokens,
                k_source,
            ) in enumerate(kept_meta):
                if k_kind != item_kind:
                    continue
                if abs((k_dt - dt).total_seconds()) > DEDUPE_WINDOW_HOURS * 3600:
                    continue
                k_syms = set(kept[idx].get("syms") or ())
                same_sym = bool(item_syms and k_syms and (item_syms & k_syms))
                if item_kind == "filing":
                    if norm_title and norm_title == k_norm_title:
                        match_idx = idx
                        break
                    if same_sym and filing_event and filing_event == k_filing_event:
                        match_idx = idx
                        break
                    if (
                        same_sym
                        and item_source == "NSE Bulk"
                        and k_source == "NSE Bulk"
                        and dt.date() == k_dt.date()
                    ):
                        match_idx = idx
                        break
                    if (
                        same_sym
                        and len(filing_event_tokens) >= 2
                        and len(k_filing_event_tokens) >= 2
                        and token_jaccard(filing_event_tokens, k_filing_event_tokens) >= DEDUPE_JACCARD_THRESHOLD
                    ):
                        match_idx = idx
                        break
                else:
                    if norm_title and norm_title == k_norm_title:
                        match_idx = idx
                        break
                    if (
                        len(tokens) >= 3
                        and len(k_tokens) >= 3
                        and token_jaccard(tokens, k_tokens) >= DEDUPE_JACCARD_THRESHOLD
                    ):
                        match_idx = idx
                        break
                    if (
                        same_sym
                        and min(len(tokens), len(k_tokens)) >= 4
                        and token_overlap(tokens, k_tokens) >= 0.80
                    ):
                        match_idx = idx
                        break

        if match_idx is not None:
            primary = kept[match_idx]
            # Union symbols, sectors, catalysts
            p_syms = list(primary.get("syms") or [])
            for s in item.get("syms") or []:
                if s not in p_syms:
                    p_syms.append(s)
            primary["syms"] = p_syms[:8]

            p_secs = list(primary.get("secs") or [])
            for sc in item.get("secs") or []:
                if sc not in p_secs:
                    p_secs.append(sc)
            primary["secs"] = p_secs[:5]

            p_cat = sorted(set((primary.get("cat") or []) + (item.get("cat") or [])))
            primary["cat"] = p_cat

            if not primary.get("d") and item.get("d"):
                primary["d"] = item["d"]

            # Attach alternate source link if distinct outlet/url
            p_also = list(primary.get("also") or [])
            existing_also_urls = {canonical_url(primary.get("u"))} | {
                canonical_url(a.get("u")) for a in p_also
            }
            existing_also_srcs = {primary.get("s")} | {a.get("s") for a in p_also}
            merged_srcs = set(existing_also_srcs)
            if item.get("s"):
                merged_srcs.add(item.get("s"))
            for a in item.get("also") or []:
                if isinstance(a, dict) and a.get("s"):
                    merged_srcs.add(a.get("s"))
            if (
                len(p_also) < MAX_ALSO_SOURCES
                and c_url
                and c_url not in existing_also_urls
                and item.get("s") not in existing_also_srcs
            ):
                p_also.append({"s": item.get("s", "Source"), "u": item.get("u", "")})
            primary["also"] = p_also

            sc_val = max(
                int(primary.get("sc") or 1),
                int(item.get("sc") or 1),
                len({s for s in merged_srcs if s}),
            )
            if sc_val >= 2:
                primary["sc"] = sc_val
                primary["tr"] = 1
            elif item.get("tr") == 1:
                primary["tr"] = 1

            if "sent" not in primary:
                sent_val = item.get("sent")
                if sent_val not in (-1, 1):
                    sent_val = classify_sentiment(primary.get("t", ""), primary.get("cat"), primary.get("side"))
                if sent_val in (-1, 1):
                    primary["sent"] = int(sent_val)
            continue

        entry: dict[str, Any] = {
            "id": item.get("id") or make_item_id(item.get("u", ""), item.get("t", "")),
            "t": item.get("t", ""),
            "d": item.get("d", ""),
            "u": item.get("u", ""),
            "s": item.get("s", "News"),
            "p": format_ist_iso(dt),
            "k": item_kind,
            "syms": list(item.get("syms") or [])[:8],
            "secs": list(item.get("secs") or [])[:5],
            "cat": sorted(set(item.get("cat") or [])),
            "also": list(item.get("also") or [])[:MAX_ALSO_SOURCES],
        }
        if item.get("side"):
            entry["side"] = str(item["side"])
        entry_srcs = {entry["s"]} | {a.get("s") for a in entry["also"] if isinstance(a, dict) and a.get("s")}
        sc_init = max(int(item.get("sc") or 1), len(entry_srcs))
        if sc_init >= 2:
            entry["sc"] = sc_init
            entry["tr"] = 1
        elif item.get("tr") == 1:
            entry["tr"] = 1
        sent_init = item.get("sent")
        if sent_init not in (-1, 0, 1):
            sent_init = classify_sentiment(entry["t"], entry["cat"], entry.get("side"))
        if sent_init in (-1, 1):
            entry["sent"] = int(sent_init)
        if c_url:
            seen_keys[dedupe_key] = len(kept)
        kept.append(entry)
        kept_meta.append(
            (dt, tokens, item_kind, norm_title, filing_event, filing_event_tokens, item_source)
        )

    kept.sort(key=lambda x: x.get("p", ""), reverse=True)
    return kept[:max_items]


def compute_trending(
    items: list[dict[str, Any]],
    stocks: dict[str, dict[str, str]],
    now: datetime | None = None,
    window_hours: int = TRENDING_WINDOW_HOURS,
    limit: int = TRENDING_LIMIT,
) -> list[dict[str, Any]]:
    ref_now = now.astimezone(IST) if now else datetime.now(IST)
    cutoff = ref_now - timedelta(hours=window_hours)
    counts: dict[str, int] = {}
    for item in items:
        dt = parse_pub_datetime(item.get("p"))
        if dt < cutoff:
            continue
        uniq_syms = set(item.get("syms") or [])
        if item.get("k") == "news" and len(uniq_syms) >= 5:
            continue
        for sym in uniq_syms:
            counts[sym] = counts.get(sym, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    return [
        {
            "sym": sym,
            "count": cnt,
            "sec": (stocks.get(sym) or {}).get("sec", ""),
        }
        for sym, cnt in ranked
    ]


def load_existing_news(out_path: Path = OUT_PATH) -> list[dict[str, Any]]:
    if not out_path.exists():
        return []
    try:
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        items = payload.get("items")
        if not isinstance(items, list):
            return []
        return [it for it in items if isinstance(it, dict) and it.get("s") != "NSE Block"]
    except Exception as exc:
        print(f"[warn] Could not read existing {out_path}: {exc}")
        return []


def _fetch_google_feeds_paced(
    feeds: list[tuple[str, str]],
    delay_sec: float = 0.5,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, feed in enumerate(feeds):
        if idx > 0 and delay_sec > 0:
            time.sleep(delay_sec)
        out.extend(_fetch_single_rss(feed))
    return out


def fetch_and_write_news(
    db_path: Path = DB_PATH,
    out_path: Path = OUT_PATH,
) -> dict[str, Any]:
    now = datetime.now(IST)
    stocks, top_recs = load_reference_data(db_path)
    entity_index = build_entity_index(stocks)

    all_feeds = list(RSS_FEEDS) + build_targeted_rec_feeds(top_recs, batch_size=5)
    direct_feeds = [f for f in all_feeds if not f[0].startswith("Google News")]
    google_feeds = [f for f in all_feeds if f[0].startswith("Google News")]
    raw_fetched: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        rss_futures = [pool.submit(_fetch_single_rss, f) for f in direct_feeds]
        google_future = pool.submit(_fetch_google_feeds_paced, google_feeds, 0.5)
        nse_future = pool.submit(fetch_nse_announcements, stocks, FETCH_TIMEOUT_SEC)
        deals_future = pool.submit(fetch_nse_smart_money_deals, stocks, FETCH_TIMEOUT_SEC)

        for fut in concurrent.futures.as_completed(rss_futures):
            try:
                raw_fetched.extend(fut.result())
            except Exception as exc:
                print(f"[warn] RSS worker error: {exc}")

        try:
            raw_fetched.extend(google_future.result())
        except Exception as exc:
            print(f"[warn] Google News worker error: {exc}")

        try:
            nse_items = nse_future.result()
            raw_fetched.extend(nse_items)
            print(f"[info] NSE corporate filings kept: {len(nse_items)}")
        except Exception as exc:
            print(f"[warn] NSE worker error: {exc}")

        try:
            deal_items = deals_future.result()
            raw_fetched.extend(deal_items)
            print(f"[info] NSE Smart Money grouped deals kept: {len(deal_items)}")
        except Exception as exc:
            print(f"[warn] NSE deals worker error: {exc}")

    finalized_new = [finalize_item(r, entity_index) for r in raw_fetched]
    existing = load_existing_news(out_path)
    if not finalized_new and existing:
        print(f"[warn] Empty fetch returned 0 items; keeping existing {out_path} ({len(existing)} items).")
        return {
            "updatedAt": format_ist_iso(now),
            "total": len(existing),
            "trending": compute_trending(existing, stocks, now=now),
            "upcomingResults": extract_upcoming_results(existing, now=now),
            "items": existing,
        }
    merged = merge_and_prune_news(existing, finalized_new, now=now)
    trending = compute_trending(merged, stocks, now=now)
    upcoming_results = extract_upcoming_results(merged, now=now)

    payload = {
        "updatedAt": format_ist_iso(now),
        "total": len(merged),
        "trending": trending,
        "upcomingResults": upcoming_results,
        "items": merged,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    out_path.write_text(raw_json, encoding="utf-8")

    gz_size = len(gzip.compress(raw_json.encode("utf-8")))
    print(
        f"[ok] Wrote {out_path} | fetched={len(finalized_new)} "
        f"total={len(merged)} trending={len(trending)} "
        f"raw={len(raw_json) / 1024:.1f}KB gz={gz_size / 1024:.1f}KB"
    )
    return payload


if __name__ == "__main__":
    fetch_and_write_news()
