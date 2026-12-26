import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import signal_returns as sr  # noqa: E402


def _write_sample_news(tmp_path):
    p = tmp_path / "web_news.json"
    payload = {
        "updatedAt": "2026-12-26T10:00:00+05:30",
        "items": [
            {
                "id": "n1",
                "t": "JINDRILL wins Rs 450 cr ONGC rig order",
                "p": "2026-12-23T11:00:00+05:30",
                "k": "news",
                "syms": ["JINDRILL"],
                "cat": ["ORDER"],
                "sc": 3,
                "tr": 1,
                "sent": 1,
            },
            {
                "id": "n2",
                "t": "JINDRILL bulk deal buy",
                "p": "2026-12-20T16:00:00+05:30",
                "k": "filing",
                "syms": ["JINDRILL"],
                "cat": ["DEAL", "SMART_MONEY"],
                "side": "BUY",
                "sent": 1,
            },
            {
                "id": "n3",
                "t": "Post-close breakout recap (MUST NOT LEAK into Dec 24 signal)",
                "p": "2026-12-24T18:00:00+05:30",
                "k": "news",
                "syms": ["JINDRILL"],
                "cat": ["RISK"],
                "sent": -1,
            },
            {
                "id": "n4",
                "t": "Old baseline item establishing window start",
                "p": "2026-12-10T10:00:00+05:30",
                "k": "news",
                "syms": ["OTHER"],
                "cat": [],
            },
        ],
    }
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def test_news_context_leak_free_cutoff_and_null_history(tmp_path):
    news_path = _write_sample_news(tmp_path)
    min_d, max_d, by_sym = sr.load_news_index_for_stamping(news_path)
    assert min_d == "2026-12-10"
    assert max_d == "2026-12-26"

    # Historical signal before news window must remain NULL (None)
    assert sr.compute_signal_news_context("JINDRILL", "2025-05-01", by_sym, min_d, max_d) is None

    # Signal on 2026-12-24 must include n1 & n2, and STRICTLY EXCLUDE post-close 18:00 n3
    raw = sr.compute_signal_news_context("JINDRILL", "2026-12-24", by_sym, min_d, max_d)
    assert raw is not None
    ctx = json.loads(raw)
    assert ctx["v"] == 1
    assert ctx["n7"] == 2
    assert ctx["d7"] == 2
    assert ctx["tr"] == 1
    assert ctx["out"] == 3
    assert ctx["pos"] == 2
    assert ctx["neg"] == 0  # n3 excluded!
    assert ctx["s"] == 1.0
    assert ctx["sm"] == 1
    # Catalyst bits: ORDER(2) | DEAL(8) | Filing(32) | Trending(64) = 106 (no RISK(16) from n3!)
    assert (ctx["c"] & 16) == 0
    assert (ctx["c"] & 2) == 2
    assert (ctx["c"] & 32) == 32
    assert (ctx["c"] & 64) == 64

    # Quiet symbol inside active window gets explicit 0s (distinguishable from historical NULL)
    quiet = json.loads(sr.compute_signal_news_context("QUIETCO", "2026-12-24", by_sym, min_d, max_d))
    assert quiet["n7"] == 0
    assert quiet["tr"] == 0
    assert quiet["pos"] == 0
    assert quiet["neg"] == 0
    assert quiet["s"] == 0.0


def test_news_context_preserved_not_overwritten(tmp_path):
    news_path = _write_sample_news(tmp_path)
    db_path = tmp_path / "sr.db"
    conn = sqlite3.connect(str(db_path))
    frozen_val = '{"v":1,"n7":9,"d7":5,"tr":1,"out":4,"pos":5,"neg":1,"s":0.67,"c":2,"sm":1}'
    pd.DataFrame(
        [
            {"Symbol": "JINDRILL", "Signal_Type": "Steady Accumulation", "Signal_date": "2026-12-24", "News_Context": frozen_val},
            {"Symbol": "QUIETCO", "Signal_Type": "Steady Accumulation", "Signal_date": "2026-12-24", "News_Context": None},
            {"Symbol": "OLDCO", "Signal_Type": "Golden cross", "Signal_date": "2024-06-01", "News_Context": None},
        ]
    ).to_sql("SIGNAL_RETURNS", conn, if_exists="replace", index=False)
    conn.close()

    stamped = sr.stamp_recent_news_context_in_db(db_path, news_path=news_path)
    assert stamped == 1  # Only QUIETCO stamped; JINDRILL frozen, OLDCO pre-window

    conn = sqlite3.connect(str(db_path))
    rows = dict(conn.execute("SELECT Symbol, News_Context FROM SIGNAL_RETURNS").fetchall())
    conn.close()
    assert rows["JINDRILL"] == frozen_val
    assert json.loads(rows["QUIETCO"])["n7"] == 0
    assert rows["OLDCO"] is None
