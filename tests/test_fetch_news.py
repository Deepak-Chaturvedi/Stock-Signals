"""Unit tests for src/fetch_news.py."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

import fetch_news as fn  # noqa: E402

IST = timezone(timedelta(hours=5, minutes=30))


def _sample_entity_index():
    stocks = {
        "TCS": {
            "name": "Tata Consultancy Services Limited",
            "clean_name": fn.clean_company_name("Tata Consultancy Services Limited"),
            "sec": "IT",
            "pi": "Nifty IT",
        },
        "RELIANCE": {
            "name": "Reliance Industries Limited",
            "clean_name": fn.clean_company_name("Reliance Industries Limited"),
            "sec": "Energy",
            "pi": "Nifty Energy",
        },
        "OIL": {
            "name": "Oil India Limited",
            "clean_name": fn.clean_company_name("Oil India Limited"),
            "sec": "Energy",
            "pi": "Nifty Energy",
        },
        "YES": {
            "name": "Yes Bank Limited",
            "clean_name": fn.clean_company_name("Yes Bank Limited"),
            "sec": "Banking",
            "pi": "Nifty Bank",
        },
    }
    return fn.build_entity_index(stocks)


def test_parse_rss2_and_strip_html():
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Markets</title>
        <item>
          <title><![CDATA[TCS wins <b>$500M</b> order in Europe - Economic Times]]></title>
          <link>https://economictimes.indiatimes.com/tcs-order?utm_source=rss</link>
          <description><![CDATA[<p>Tata Consultancy Services secured a multi-year deal.</p>]]></description>
          <pubDate>Wed, 23 Dec 2026 09:00:00 +0000</pubDate>
          <source>Economic Times</source>
        </item>
      </channel>
    </rss>"""
    items = fn.parse_rss_xml(xml, "Google News")
    assert len(items) == 1
    assert items[0]["t"] == "TCS wins $500M order in Europe"
    assert items[0]["d"] == "Tata Consultancy Services secured a multi-year deal."
    assert items[0]["s"] == "Economic Times"
    assert items[0]["k"] == "news"
    assert items[0]["p"].startswith("2026-12-23T14:30:00")


def test_parse_atom_feed():
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>Sample Atom</title>
      <entry>
        <title>Reliance Q3 net profit rises 12% YoY</title>
        <link rel="alternate" href="https://example.com/ril-q3" />
        <summary>Strong refining margins boosted earnings.</summary>
        <updated>2026-12-23T10:00:00Z</updated>
      </entry>
    </feed>"""
    items = fn.parse_rss_xml(xml, "Example Feed")
    assert len(items) == 1
    assert items[0]["u"] == "https://example.com/ril-q3"
    assert items[0]["t"] == "Reliance Q3 net profit rises 12% YoY"
    assert items[0]["p"].startswith("2026-12-23T15:30:00")


def test_parse_nse_announcements_filters_boilerplate():
    records = [
        {
            "symbol": "TCS",
            "sm_name": "Tata Consultancy Services Limited",
            "desc": "Loss of Share Certificate",
            "attchmntText": "Intimation under Regulation 39(3) for loss of share certificate",
            "attchmntFile": "https://nsearchives.nseindia.com/loss.pdf",
            "an_dt": "23-Dec-2026 14:10:00",
        },
        {
            "symbol": "TCS",
            "sm_name": "Tata Consultancy Services Limited",
            "desc": "Updates",
            "attchmntText": "Company bags Rs 1,200 crore order from European bank",
            "attchmntFile": "https://nsearchives.nseindia.com/order.pdf",
            "an_dt": "23-Dec-2026 15:05:00",
        },
        {
            "symbol": "RELIANCE",
            "sm_name": "Reliance Industries Limited",
            "desc": "Closure of Trading Window",
            "attchmntText": "Trading window shall remain closed from Jan 1",
            "attchmntFile": "https://nsearchives.nseindia.com/tw.pdf",
            "an_dt": "23-Dec-2026 16:00:00",
        },
    ]
    parsed = fn.parse_nse_announcements(records)
    assert len(parsed) == 1
    assert parsed[0]["k"] == "filing"
    assert parsed[0]["s"] == "NSE Filing"
    assert parsed[0]["_seed_syms"] == ["TCS"]


def test_entity_matching_and_short_word_guard():
    idx = _sample_entity_index()

    syms, secs = fn.match_entities(
        "Crude oil prices surge globally; banks say yes to rate cuts",
        "Refining margins in focus.",
        idx,
    )
    assert "OIL" not in syms
    assert "YES" not in syms

    syms2, secs2 = fn.match_entities(
        "TCS bags new deal while NSE:OIL posts strong output",
        "IT stocks rally.",
        idx,
    )
    assert "TCS" in syms2
    assert "OIL" in syms2
    assert "IT" in secs2
    assert "Energy" in secs2

    syms3, _ = fn.match_entities("Reliance Industries plans capex", "", idx)
    assert "RELIANCE" in syms3


def test_catalyst_tagging():
    assert "ORDER" in fn.tag_catalysts("Company bags Rs 500 Cr EPC order", "")
    assert "RESULTS" in fn.tag_catalysts("Q3 FY26 net profit jumps 22% YoY", "")
    assert "DIVIDEND" in fn.tag_catalysts("Board declares interim dividend of Rs 15", "")
    assert "DEAL" in fn.tag_catalysts("Promoter buys 2.5% stake via block deal", "")
    assert "RISK" in fn.tag_catalysts("SEBI imposes penalty after CFO resignation", "")


def test_dedupe_also_sources_and_rolling_prune():
    now = datetime(2026, 12, 23, 21, 0, tzinfo=IST)
    existing = [
        {
            "id": "old1",
            "t": "Ancient headline from last month",
            "d": "Expired item",
            "u": "https://example.com/old",
            "s": "Mint",
            "p": (now - timedelta(days=35)).isoformat(),
            "k": "news",
            "syms": ["TCS"],
            "secs": ["IT"],
            "cat": [],
            "also": [],
        },
        {
            "id": "a1",
            "t": "TCS wins major European banking contract worth 500 million",
            "d": "",
            "u": "https://et.example.com/tcs-win",
            "s": "Economic Times",
            "p": (now - timedelta(hours=2)).isoformat(),
            "k": "news",
            "syms": ["TCS"],
            "secs": ["IT"],
            "cat": ["ORDER"],
            "also": [],
        },
    ]
    new_items = [
        {
            "id": "a2",
            "t": "TCS wins major European banking contract worth 500 million dollars",
            "d": "Detailed summary from LiveMint.",
            "u": "https://mint.example.com/tcs-contract",
            "s": "LiveMint",
            "p": (now - timedelta(hours=1)).isoformat(),
            "k": "news",
            "syms": ["TCS"],
            "secs": ["IT"],
            "cat": ["ORDER"],
            "also": [],
        },
    ]
    merged = fn.merge_and_prune_news(existing, new_items, now=now, max_age_days=30, max_items=600)
    assert len(merged) == 1
    assert merged[0]["d"] == "Detailed summary from LiveMint."
    assert len(merged[0]["also"]) == 1
    assert merged[0]["also"][0]["s"] == "Economic Times"


def test_parse_nse_rss_xml():
    stocks = {
        "LEMONTREE": {"name": "Lemon Tree Hotels Limited", "clean_name": "LEMON TREE HOTELS", "sec": "Consumer Services", "pi": ""},
        "POLICYBZR": {"name": "PB Fintech Limited", "clean_name": "PB FINTECH", "sec": "Financials", "pi": ""},
        "BARTRONICS": {"name": "Avio Smart Market Stack Limited", "clean_name": "AVIO SMART MARKET STACK", "sec": "IT", "pi": ""},
    }
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <item>
          <title>Avio Smart Market Stack Limited</title>
          <link>https://nsearchives.nseindia.in/corporate/BARTRONICS1_23122026230659_Outcome_of_BM.pdf</link>
          <description>Avio Smart Market Stack Limited has informed the Exchange about board decision on expansion. |SUBJECT: Outcome of Board Meeting</description>
          <pubDate>23-Dec-2026 23:07:35</pubDate>
        </item>
        <item>
          <title>PB Fintech Limited</title>
          <link>https://nsearchives.nseindia.in/corporate/POLICYBZR_23122026225635_Loss.pdf</link>
          <description>Intimation regarding Loss of Share Certificate under Regulation 39(3). |SUBJECT: Loss of Share Certificate</description>
          <pubDate>23-Dec-2026 22:56:50</pubDate>
        </item>
        <item>
          <title>Lemon Tree Hotels Limited</title>
          <link>https://nsearchives.nseindia.in/corporate/LEMONTREE_23122026225115_press.pdf</link>
          <description>Lemon Tree Hotels Limited has informed the Exchange regarding a press release titled Opening of new hotel. |SUBJECT: Press Release</description>
          <pubDate>23-Dec-2026 22:51:50</pubDate>
        </item>
      </channel>
    </rss>"""
    parsed = fn.parse_nse_rss_xml(xml, stocks=stocks)
    assert len(parsed) == 2
    assert parsed[0]["k"] == "filing"
    assert parsed[0]["s"] == "NSE Filing"
    assert parsed[0]["_seed_syms"] == ["BARTRONICS"]
    assert parsed[0]["u"].startswith("https://nsearchives.nseindia.com/corporate/")
    assert parsed[0]["t"] == "BARTRONICS: board decision on expansion"
    assert "|SUBJECT:" not in parsed[0]["d"]
    assert parsed[1]["_seed_syms"] == ["LEMONTREE"]
    assert parsed[1]["t"] == "LEMONTREE: Opening of new hotel"


def test_parse_rss_sanitizes_unescaped_ampersands():
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <item>
          <title>M&M and L&T lead Nifty rally</title>
          <link>https://example.com/mm-lt</link>
          <description>Auto & infra stocks gained today.</description>
          <pubDate>Wed, 23 Dec 2026 09:00:00 +0000</pubDate>
        </item>
      </channel>
    </rss>"""
    items = fn.parse_rss_xml(xml, "Financial Express")
    assert len(items) == 1
    assert items[0]["t"] == "M&M and L&T lead Nifty rally"
    assert items[0]["d"] == "Auto & infra stocks gained today."


def test_nse_rss_extracts_smart_event_headline():
    stocks = {
        "LEMONTREE": {"name": "Lemon Tree Hotels Limited", "clean_name": "LEMON TREE HOTELS", "sec": "Consumer Services", "pi": ""},
        "MAXIND": {"name": "Max India Limited", "clean_name": "MAX INDIA", "sec": "Healthcare", "pi": ""},
    }
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <item>
          <title>Lemon Tree Hotels Limited</title>
          <link>https://nsearchives.nseindia.in/corporate/LEMONTREE_23122026225115_press.pdf</link>
          <description>Lemon Tree Hotels Limited has informed the Exchange regarding a press release dated December 23, 2026, titled "Opening of Lemon Tree Hotel, Sasan Gir". |SUBJECT: Press Release</description>
          <pubDate>23-Dec-2026 22:51:50</pubDate>
        </item>
        <item>
          <title>Max India Limited</title>
          <link>https://nsearchives.nseindia.in/corporate/MAXIND_23122026230529_Reg30.pdf</link>
          <description>Max India Limited has informed the Exchange about acquisition and restructuring of subsidiary operations. |SUBJECT: General Updates</description>
          <pubDate>23-Dec-2026 23:06:02</pubDate>
        </item>
      </channel>
    </rss>"""
    parsed = fn.parse_nse_rss_xml(xml, stocks=stocks)
    by_sym = {p["_seed_syms"][0]: p for p in parsed}
    assert by_sym["LEMONTREE"]["t"] == "LEMONTREE: Opening of Lemon Tree Hotel, Sasan Gir"
    assert "acquisition and restructuring" in by_sym["MAXIND"]["t"]


def test_parse_nse_action_and_results_rss_keep_shared_urls():
    action_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Shivalik Bimetal Controls Limited - Ex-Date: 24-Dec-2026</title>
        <link>https://www.nseindia.com/companies-listing/corporate-filings-actions</link>
        <description>SERIES:EQ |PURPOSE:BONUS 2:1 |FACE VALUE:2 |RECORD DATE:24-Dec-2026</description>
        <pubDate>23-Dec-2026 06:12:20</pubDate>
      </item>
      <item>
        <title>Indian Oil Corporation Limited - Ex-Date: 30-Dec-2026</title>
        <link>https://www.nseindia.com/companies-listing/corporate-filings-actions</link>
        <description>SERIES:EQ |PURPOSE:INTERIM DIVIDEND - RS 3 PER SHARE |FACE VALUE:10</description>
        <pubDate>23-Dec-2026 06:12:20</pubDate>
      </item>
    </channel></rss>"""
    actions = fn.parse_nse_rss_xml(action_xml, feed_kind="action")
    assert len(actions) == 2
    assert "BONUS 2:1" in actions[0]["t"]
    assert "INTERIM DIVIDEND" in actions[1]["t"]

    now = datetime(2026, 12, 24, 0, 15, tzinfo=IST)
    merged = fn.merge_and_prune_news([], actions, now=now, max_age_days=90, max_items=1200)
    assert len(merged) == 2


def test_parse_nse_deals_csv_filters_groups_and_dedupes():
    bulk_csv = "\n".join([
        "Date,Symbol,Security Name,Client Name,Buy/Sell,Quantity Traded,Trade Price / Wght. Avg. Price,Remarks",
        # Intraday round-trip (must be dropped)
        "23-DEC-2026,CHURN,Churn Ltd,HFT TRADER,BUY,100000,100.00,-",
        "23-DEC-2026,CHURN,Churn Ltd,HFT TRADER,SELL,100000,101.00,-",
        # Small non-superstar (must be dropped)
        "23-DEC-2026,TINY,Tiny Ltd,UNKNOWN RETAIL,BUY,1000,100.00,-",
        # Superstar small deal (must be kept!)
        "23-DEC-2026,KEDIASTK,Kedia Pick Ltd,VIJAY KEDIA,BUY,10000,500.00,-",
        # Institutional >= 10 Cr grouped into 1 card labeled NSE Bulk
        "23-DEC-2026,RPEL,Raghav Productivity Enh L,TATA AIA LIFE INSURANCE COMPANY LIMITED,BUY,697677,1720.00,-",
        "23-DEC-2026,RPEL,Raghav Productivity Enh L,ABU DHABI INVESTMENT AUTHORITY,BUY,233700,1720.00,-",
        # Duplicate row (must dedupe)
        "23-DEC-2026,RPEL,Raghav Productivity Enh L,TATA AIA LIFE INSURANCE COMPANY LIMITED,BUY,697677,1720.00,-",
        # Institutional sell >= 10 Cr
        "23-DEC-2026,SILL,Silverton Ltd,GOLDMAN SACHS BANK EUROPE SE,SELL,1450000,71.70,-",
    ])
    items = fn.parse_nse_deals_csv(bulk_csv)
    by_sym = {it["_seed_syms"][0]: it for it in items}
    assert set(by_sym.keys()) == {"KEDIASTK", "RPEL", "SILL"}
    assert by_sym["KEDIASTK"]["side"] == "BUY"
    assert by_sym["KEDIASTK"]["s"] == "NSE Bulk"
    assert "SMART_MONEY" in by_sym["KEDIASTK"]["cat"]
    assert by_sym["RPEL"]["s"] == "NSE Bulk"
    assert by_sym["RPEL"]["side"] == "BUY"
    assert "buy" in by_sym["RPEL"]["t"].lower()
    assert by_sym["SILL"]["side"] == "SELL"
    assert by_sym["SILL"]["s"] == "NSE Bulk"


def test_load_existing_news_drops_legacy_nse_block(tmp_path):
    news_file = tmp_path / "web_news.json"
    news_file.write_text(
        '{"items":[{"s":"NSE Block","t":"Legacy block"},{"s":"NSE Bulk","t":"Keep bulk"},{"s":"LiveMint","t":"Keep news"}]}',
        encoding="utf-8",
    )
    loaded = fn.load_existing_news(news_file)
    assert [it["s"] for it in loaded] == ["NSE Bulk", "LiveMint"]


def test_fetch_news_does_not_touch_stocks_db():
    db_path = ROOT_DIR / "data" / "stocks.db"
    if not db_path.exists():
        return
    before_stat = db_path.stat()
    stocks, top_recs = fn.load_reference_data(db_path)
    after_stat = db_path.stat()
    assert len(stocks) > 0
    assert isinstance(top_recs, list)
    assert before_stat.st_size == after_stat.st_size
    assert before_stat.st_mtime_ns == after_stat.st_mtime_ns


def test_dedupe_identical_nse_xbrl_filings_and_trending_count():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=IST)
    items = []
    for i in range(10):
        items.append(
            {
                "id": f"hz{i}",
                "t": "Horizon Industrial Parks Limited: Acquisition (including agreement to acquire)-XBRL",
                "d": "Horizon Industrial Parks Limited has informed the Exchange regarding Acquisition (including agreement to acquire)",
                "u": f"https://nsearchives.nseindia.com/corporate/xbrl/HORIZONIND_2412202612000{i}_acq.xml",
                "s": "NSE Filing",
                "p": (now - timedelta(hours=22)).isoformat(),
                "k": "filing",
                "syms": ["HORIZONIND"],
                "secs": ["Realty"],
                "cat": ["DEAL"],
                "also": [],
            }
        )
    items.extend(
        [
            {
                "id": "bel1",
                "t": "BEL: Order win worth Rs 1,200 crore from Defence Ministry",
                "d": "Bharat Electronics secured a new radar contract.",
                "u": "https://nsearchives.nseindia.com/corporate/BEL_24122026100001_order.pdf",
                "s": "NSE Filing",
                "p": (now - timedelta(hours=10)).isoformat(),
                "k": "filing",
                "syms": ["BEL"],
                "secs": ["Capital Goods"],
                "cat": ["ORDER"],
                "also": [],
            },
            {
                "id": "bel2",
                "t": "BEL: Board declares interim dividend of Rs 1.50 per share",
                "d": "Record date fixed for next month.",
                "u": "https://nsearchives.nseindia.com/corporate/BEL_24122026150002_div.pdf",
                "s": "NSE Filing",
                "p": (now - timedelta(hours=5)).isoformat(),
                "k": "filing",
                "syms": ["BEL"],
                "secs": ["Capital Goods"],
                "cat": ["DIVIDEND"],
                "also": [],
            },
        ]
    )

    merged = fn.merge_and_prune_news([], items, now=now)
    horizon_items = [it for it in merged if "HORIZONIND" in (it.get("syms") or [])]
    assert len(horizon_items) == 1
    assert len(horizon_items[0]["also"]) == 0  # Same "NSE Filing" source is not duplicated

    stocks = {
        "HORIZONIND": {"sec": "Realty"},
        "BEL": {"sec": "Capital Goods"},
    }
    trending = fn.compute_trending(merged, stocks, now=now)
    assert trending[0]["sym"] == "BEL"
    assert trending[0]["count"] == 2
    assert trending[1]["sym"] == "HORIZONIND"
    assert trending[1]["count"] == 1


def test_dedupe_nse_pdf_and_xbrl_pair_with_different_prefixes():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=IST)
    ts = (now - timedelta(hours=6)).isoformat()
    pdf_item = {
        "id": "pdf1",
        "t": "HORIZONIND: Acquisition (including agreement to acquire)",
        "d": "Horizon Industrial Parks Limited has informed the Exchange regarding Acquisition (including agreement to acquire)",
        "u": "https://nsearchives.nseindia.com/corporate/HORIZONIND_25122026040000_acq.pdf",
        "s": "NSE Filing",
        "p": ts,
        "k": "filing",
        "syms": ["HORIZONIND"],
        "secs": ["Realty"],
        "cat": ["DEAL"],
        "also": [],
    }
    xbrl_item = {
        "id": "xbrl1",
        "t": "Horizon Industrial Parks Limited: Acquisition (including agreement to acquire)-XBRL",
        "d": "Horizon Industrial Parks Limited has informed the Exchange regarding Acquisition (including agreement to acquire)",
        "u": "https://nsearchives.nseindia.com/corporate/xbrl/HORIZONIND_25122026040000_acq.xml",
        "s": "NSE Filing",
        "p": ts,
        "k": "filing",
        "syms": ["HORIZONIND"],
        "secs": ["Realty"],
        "cat": ["DEAL"],
        "also": [],
    }

    merged = fn.merge_and_prune_news([], [xbrl_item, pdf_item], now=now)
    assert len(merged) == 1
    assert "-XBRL" not in merged[0]["t"]
    assert merged[0]["t"] == "HORIZONIND: Acquisition (including agreement to acquire)"


def test_distinct_filings_same_symbol_not_merged():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=IST)
    filings = [
        {
            "id": "tcs1",
            "t": "TCS: Acquisition (including agreement to acquire)",
            "d": "Acquisition filing.",
            "u": "https://nsearchives.nseindia.com/corporate/TCS_25122026090000_acq.pdf",
            "s": "NSE Filing",
            "p": (now - timedelta(hours=2)).isoformat(),
            "k": "filing",
            "syms": ["TCS"],
            "secs": ["IT"],
            "cat": ["DEAL"],
            "also": [],
        },
        {
            "id": "tcs2",
            "t": "TCS: Interim dividend declared by board",
            "d": "Dividend filing.",
            "u": "https://nsearchives.nseindia.com/corporate/TCS_25122026093000_div.pdf",
            "s": "NSE Filing",
            "p": (now - timedelta(hours=1)).isoformat(),
            "k": "filing",
            "syms": ["TCS"],
            "secs": ["IT"],
            "cat": ["DIVIDEND"],
            "also": [],
        },
    ]

    merged = fn.merge_and_prune_news([], filings, now=now)
    assert len(merged) == 2


def test_dedupe_short_headline_and_syndicated_news():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=IST)
    items = [
        {
            "id": "s1",
            "t": "Nifty hits high",
            "d": "",
            "u": "https://news.google.com/rss/articles/short-1",
            "s": "Economic Times",
            "p": (now - timedelta(hours=3)).isoformat(),
            "k": "news",
            "syms": [],
            "secs": [],
            "cat": [],
            "also": [],
        },
        {
            "id": "s2",
            "t": "Nifty hits high",
            "d": "Benchmark index touched a record level.",
            "u": "https://www.livemint.com/markets/nifty-hits-high",
            "s": "LiveMint",
            "p": (now - timedelta(hours=2)).isoformat(),
            "k": "news",
            "syms": [],
            "secs": [],
            "cat": [],
            "also": [],
        },
        {
            "id": "syn1",
            "t": "TCS bags Rs 1,200 crore order from European bank",
            "d": "Deal spans five years.",
            "u": "https://et.example.com/tcs-europe-order",
            "s": "Economic Times",
            "p": (now - timedelta(hours=5)).isoformat(),
            "k": "news",
            "syms": ["TCS"],
            "secs": ["IT"],
            "cat": ["ORDER"],
            "also": [],
        },
        {
            "id": "syn2",
            "t": "Stocks in focus today: TCS bags Rs 1,200 crore order from European bank amid IT rally",
            "d": "Shares gained in early trade.",
            "u": "https://mint.example.com/stocks-focus-tcs-order",
            "s": "LiveMint",
            "p": (now - timedelta(hours=4)).isoformat(),
            "k": "news",
            "syms": ["TCS"],
            "secs": ["IT"],
            "cat": ["ORDER"],
            "also": [],
        },
    ]

    merged = fn.merge_and_prune_news([], items, now=now)
    assert len(merged) == 2

    nifty = [it for it in merged if "nifty" in it["t"].lower()][0]
    assert nifty["d"] == "Benchmark index touched a record level."
    assert len(nifty["also"]) == 1
    assert nifty["also"][0]["s"] == "Economic Times"

    tcs = [it for it in merged if "TCS" in it["syms"]][0]
    assert len(tcs["also"]) == 1
    assert tcs["also"][0]["s"] == "Economic Times"


def test_dedupe_same_day_nse_bulk_card():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=IST)
    bulk_items = [
        {
            "id": "b1",
            "t": "RPEL: Tata AIA Life buys ₹120.0 Cr (6.98L sh @ ₹1,720)",
            "d": "Bulk Deal · Raghav Productivity Enh L",
            "u": "https://www.nseindia.com/get-quotes/equity?symbol=RPEL",
            "s": "NSE Bulk",
            "p": (now - timedelta(hours=16)).isoformat(),
            "k": "filing",
            "syms": ["RPEL"],
            "secs": ["Industrials"],
            "cat": ["DEAL", "SMART_MONEY"],
            "side": "BUY",
            "also": [],
        },
        {
            "id": "b2",
            "t": "RPEL: Tata AIA Life, Abu Dhabi Investment buy ₹160.2 Cr (9.31L sh @ ₹1,720)",
            "d": "Bulk Deal · Raghav Productivity Enh L · 2 deals",
            "u": "https://www.nseindia.com/get-quotes/equity?symbol=RPEL",
            "s": "NSE Bulk",
            "p": (now - timedelta(hours=16)).isoformat(),
            "k": "filing",
            "syms": ["RPEL"],
            "secs": ["Industrials"],
            "cat": ["DEAL", "SMART_MONEY"],
            "side": "BUY",
            "also": [],
        },
    ]

    merged = fn.merge_and_prune_news([], bulk_items, now=now)
    assert len(merged) == 1
    assert "2 deals" in merged[0]["d"]


def test_entity_matching_avoids_suffix_collisions_and_links_bluechips():
    raw_stocks = {
        "MAHLOG": ("Mahindra Logistics Limited", "Industrials"),
        "TECHM": ("Tech Mahindra Limited", "IT"),
        "RPOWER": ("Reliance Power Limited", "Power"),
        "RELIANCE": ("Reliance Industries Limited", "Energy"),
        "PERSISTENT": ("Persistent Systems Limited", "IT"),
        "AIRTELPP": ("Bharti Airtel Limited", "Telecom"),
        "BHARTIARTL": ("Bharti Airtel Limited", "Telecom"),
        "ICICIBANK": ("ICICI Bank Limited", "Financials"),
        "BOSCHLTD": ("Bosch Limited", "Auto"),
        "MARUTI": ("Maruti Suzuki India Limited", "Auto"),
        "NSE": ("National Stock Exchange of India Ltd", ""),
        "MOTILALOFS": ("Motilal Oswal Financial Services Limited", "Financials"),
    }
    stocks = {
        sym: {
            "name": name,
            "clean_name": fn.clean_company_name(name),
            "sec": sec,
            "pi": "",
        }
        for sym, (name, sec) in raw_stocks.items()
    }
    idx = fn.build_entity_index(stocks)

    # Tech Mahindra must NOT tag MAHLOG
    syms, _ = fn.match_entities("Tech Mahindra slips 2% on weak IT demand", "", idx)
    assert "TECHM" in syms
    assert "MAHLOG" not in syms

    # Reliance Industries must NOT get hijacked by RPOWER
    syms, _ = fn.match_entities("Reliance Industries reports strong O2C margins", "", idx)
    assert "RELIANCE" in syms
    assert "RPOWER" not in syms

    # Macro word "persistent inflation" must NOT tag PERSISTENT
    syms, _ = fn.match_entities("Gold subdued on persistent inflation fears", "", idx)
    assert "PERSISTENT" not in syms

    # Primary equity BHARTIARTL must win over partly-paid AIRTELPP
    syms, _ = fn.match_entities("Bharti Airtel adds 2 million subscribers", "", idx)
    assert "BHARTIARTL" in syms
    assert "AIRTELPP" not in syms

    # Short blue-chips and "India"-suffixed alias should link cleanly
    syms, _ = fn.match_entities("ICICI Bank and Bosch announce capex plans", "", idx)
    assert "ICICIBANK" in syms
    assert "BOSCHLTD" in syms

    syms, _ = fn.match_entities("Maruti Suzuki launches new SUV model", "", idx)
    assert "MARUTI" in syms

    # Filing prefix resolves ICICI Bank cleanly
    syms, _ = fn.match_entities("ICICI Bank Limited: Outcome of Board Meeting", "", idx, kind="filing")
    assert "ICICIBANK" in syms

    # NSE must never be tagged as a stock ticker
    syms, _ = fn.match_entities("NSE debut expected next quarter (NSE)", "", idx)
    assert "NSE" not in syms

    # Brokerage attribution must NOT tag MOTILALOFS
    syms, _ = fn.match_entities(
        "IT Q3 preview: Where Motilal Oswal sees growth and margin pressure",
        "",
        idx,
        kind="news",
    )
    assert "MOTILALOFS" not in syms


def test_catalyst_tagging_title_first_and_entity_aware():
    # SEBI insider trading with "beyond financial results" in summary must NOT be RESULTS
    assert fn.tag_catalysts(
        "SEBI proposes wider automated trading curbs to prevent insider trading",
        "PAN-based restrictions to cover mergers, acquisitions, fundraisings beyond financial results.",
        kind="news",
        syms=[],
    ) == []

    # FII outflows must NOT be DEAL
    assert "DEAL" not in fn.tag_catalysts("Nifty drops 200 pts on heavy FII outflows", "", kind="news", syms=["TCS"])

    # Capex alone must NOT be ORDER
    assert "ORDER" not in fn.tag_catalysts("Aeroflex plans Rs 200 crore capex expansion", "", kind="news", syms=["AEROFLEX"])

    # Q3 Results Preview must NOT be RESULTS
    assert "RESULTS" not in fn.tag_catalysts("Q3 Results Preview: TCS, Infosys outlook", "", kind="news", syms=["TCS"])

    # Genuine stock Q3 results SHOULD be RESULTS
    assert "RESULTS" in fn.tag_catalysts("TCS Q3 FY27 net profit rises 12% YoY", "", kind="news", syms=["TCS"])


def test_compute_trending_skips_multi_stock_roundups():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=IST)
    items = [
        {
            "p": (now - timedelta(hours=2)).isoformat(),
            "k": "news",
            "syms": ["TCS", "INFY", "WIPRO", "TECHM", "PERSISTENT"],
        },
        {
            "p": (now - timedelta(hours=1)).isoformat(),
            "k": "filing",
            "syms": ["BEL"],
        },
    ]
    stocks = {"BEL": {"sec": "Capital Goods"}, "TCS": {"sec": "IT"}}
    trending = fn.compute_trending(items, stocks, now=now)
    assert len(trending) == 1
    assert trending[0]["sym"] == "BEL"
    assert trending[0]["count"] == 1


def test_extract_upcoming_results():
    now = datetime(2026, 12, 26, 10, 0, tzinfo=IST)
    items = [
        {
            "t": "BASF India Limited: Board Meeting — Financial Results |Meeting Date: 10-Jan-2027",
            "d": "Financial Results · Meeting Date: 10-Jan-2027",
            "k": "filing",
            "syms": ["BASF"],
            "cat": ["RESULTS"],
        },
        {
            "t": "BASF India Limited: Board Meeting — Financial Results |Meeting Date: 20-Jan-2027",
            "d": "Financial Results · Meeting Date: 20-Jan-2027",
            "k": "filing",
            "syms": ["BASF"],
            "cat": ["RESULTS"],
        },
        {
            "t": "OLDCO: Board Meeting — Financial Results |Meeting Date: 20-Dec-2026",
            "d": "Financial Results · Meeting Date: 20-Dec-2026",
            "k": "filing",
            "syms": ["OLDCO"],
            "cat": ["RESULTS"],
        },
        {
            "t": "NONRES: Board Meeting — Fund Raising |Meeting Date: 05-Jan-2027",
            "d": "Fund Raising · Meeting Date: 05-Jan-2027",
            "k": "filing",
            "syms": ["NONRES"],
            "cat": [],
        },
    ]
    res = fn.extract_upcoming_results(items, now=now, max_days=45)
    assert res == {"BASF": "2027-01-10"}


def test_classify_sentiment_and_multi_outlet_trending():
    assert fn.classify_sentiment("BEL bags Rs 1,200 crore defence order from Ministry", ["ORDER"]) == 1
    assert fn.classify_sentiment("ABC Corp net loss widens; SEBI imposes penalty", ["RISK"]) == -1
    assert fn.classify_sentiment("XYZ Q3 profit surges 40% but SEBI raid weighs on stock") == 0
    assert fn.classify_sentiment("Bulk deal update", ["SMART_MONEY"], side="BUY") == 1
    assert fn.classify_sentiment("Bulk deal update", ["SMART_MONEY"], side="SELL") == -1

    now = datetime(2026, 12, 26, 10, 0, tzinfo=IST)
    a = {
        "t": "Tata Motors bags Rs 2,500 crore EV bus order",
        "d": "Big EV order",
        "u": "https://economictimes.indiatimes.com/a",
        "s": "Economic Times",
        "p": (now - timedelta(hours=2)).isoformat(),
        "k": "news",
        "syms": ["TATAMOTORS"],
        "secs": ["Auto"],
        "cat": ["ORDER"],
        "also": [],
    }
    b = {
        "t": "Tata Motors bags Rs 2,500 crore EV bus order",
        "d": "Big EV order from state transport",
        "u": "https://www.livemint.com/b",
        "s": "LiveMint",
        "p": (now - timedelta(hours=1)).isoformat(),
        "k": "news",
        "syms": ["TATAMOTORS"],
        "secs": ["Auto"],
        "cat": ["ORDER"],
        "also": [],
    }
    merged = fn.merge_and_prune_news([], [a, b], now=now)
    assert len(merged) == 1
    assert merged[0].get("sc") == 2
    assert merged[0].get("tr") == 1
    assert merged[0].get("sent") == 1
