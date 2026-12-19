"""실시간 시세 (stockai.app.live): sessions, the stream feed and the app endpoints — all offline (fake socket/bars)."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime

import pytest

from stockai import config
from stockai.app import live
from stockai.app.live import NY, LiveFeed, session_of, wall_seconds


def ny(y, m, d, hh, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=NY)


@pytest.mark.parametrize(("when", "want"), [
    (ny(2026, 12, 17, 3, 59), "overnight"),   # Thursday
    (ny(2026, 12, 17, 4, 0), "pre"),
    (ny(2026, 12, 17, 9, 29), "pre"),
    (ny(2026, 12, 17, 9, 30), "regular"),
    (ny(2026, 12, 17, 15, 59), "regular"),
    (ny(2026, 12, 17, 16, 0), "post"),
    (ny(2026, 12, 17, 19, 59), "post"),
    (ny(2026, 12, 17, 20, 0), "overnight"),
    (ny(2026, 12, 18, 20, 0), "closed"),      # Friday night
    (ny(2026, 12, 19, 12, 0), "closed"),      # Saturday
    (ny(2026, 12, 20, 19, 59), "closed"),     # Sunday before the overnight session opens
    (ny(2026, 12, 20, 20, 0), "overnight"),
    (ny(2026, 7, 1, 9, 30).astimezone(UTC), "regular"),  # summer time, given in UTC
])
def test_session_of_follows_the_new_york_clock(when, want):
    assert session_of(when) == want


def test_wall_seconds_put_new_york_time_on_a_utc_axis():
    t = ny(2026, 12, 17, 14, 30)
    assert wall_seconds(t) == int(datetime(2026, 12, 17, 14, 30, tzinfo=UTC).timestamp())
    assert wall_seconds(t.astimezone(UTC)) == wall_seconds(t)


class FakeSocket:
    def __init__(self):
        self.subscribed: list[str] = []
        self.handler = None
        self.ready = threading.Event()
        self.stop = threading.Event()

    def subscribe(self, symbols):
        self.subscribed += list(symbols)

    def listen(self, handler):
        self.handler = handler
        self.ready.set()
        self.stop.wait(10)

    def close(self):
        self.stop.set()


def _msg(sym, price, when, **kw):
    return {"id": sym, "price": price, "time": str(int(when.timestamp() * 1000)), **kw}


def test_feed_streams_ticks_and_never_lets_an_older_snapshot_win():
    sock = FakeSocket()
    snaps: list[str] = []
    feed = LiveFeed(connect=lambda: sock, snapshot=lambda s: snaps.append(s))
    assert feed.quotes(["SPY", "SPY", ""]) == {}
    assert sock.ready.wait(5) and feed.status == "live"
    assert sock.subscribed == ["SPY"]
    t = ny(2026, 12, 17, 10, 15)
    sock.handler(_msg("SPY", 700.5, t, change=-3.5, change_percent=-0.5, day_volume=1e6))
    sock.handler({"id": "SPY"})                       # no price: ignored
    sock.handler({"id": "SPY", "price": "bad"})       # malformed: ignored, stream keeps going
    q = feed.quotes(["SPY", "QQQ"])["SPY"]
    assert q["price"] == 700.5 and q["session"] == "regular" and q["source"] == "stream"
    assert q["ny_date"] == "2026-12-17" and q["change_pct"] == -0.5 and q["wall"] == wall_seconds(t)
    time.sleep(0.2)
    assert "QQQ" in sock.subscribed  # a symbol asked for later joins the open stream
    assert "QQQ" in snaps            # ...and is filled once from 1-minute bars until it ticks

    older = {"symbol": "SPY", "price": 690.0, "time": ny(2026, 12, 17, 10, 0).astimezone(UTC).isoformat()}
    feed._snapshot = lambda s: older
    feed._fill("SPY")
    assert feed.quotes(["SPY"])["SPY"]["price"] == 700.5
    newer = {**older, "price": 701.0, "time": ny(2026, 12, 17, 10, 20).astimezone(UTC).isoformat(), "source": "1m"}
    feed._snapshot = lambda s: newer
    feed._fill("SPY")
    assert feed.quotes(["SPY"])["SPY"]["price"] == 701.0
    sock.close()


def test_feed_reports_a_dropped_connection():
    def refuse():
        raise OSError("offline")

    feed = LiveFeed(connect=refuse, snapshot=lambda s: None)
    feed.quotes(["SPY"])
    for _ in range(50):
        if feed.status == "reconnecting":
            break
        time.sleep(0.05)
    assert feed.status == "reconnecting" and "offline" in feed.error


def _bar(when, close):
    return {"at": when.astimezone(UTC).isoformat(), "time": wall_seconds(when), "ny_date": when.date().isoformat(),
            "session": session_of(when), "open": close, "high": close, "low": close, "close": close, "volume": 1.0}


def test_snapshot_change_basis_matches_a_brokerage_app(monkeypatch):
    stock = [_bar(ny(2026, 12, 16, 15, 59), 100.0), _bar(ny(2026, 12, 16, 17, 0), 99.0),
             _bar(ny(2026, 12, 17, 8, 0), 101.0), _bar(ny(2026, 12, 17, 15, 59), 104.0)]
    monkeypatch.setattr(live, "intraday_bars", lambda sym, days=1: list(bars))
    bars = stock
    q = live._yahoo_snapshot("NVDA")                      # regular session: versus yesterday's close
    assert q["session"] == "regular" and q["change"] == pytest.approx(4.0)
    bars = [*stock, _bar(ny(2026, 12, 17, 18, 30), 106.0)]
    q = live._yahoo_snapshot("NVDA")                      # after hours: versus today's regular close
    assert q["session"] == "post" and q["change"] == pytest.approx(2.0) and q["source"] == "1m"
    bars = [_bar(ny(2026, 12, 16, 16, 0), 5000.0), _bar(ny(2026, 12, 17, 15, 59), 5040.0),
            _bar(ny(2026, 12, 17, 16, 0), 5050.0)]
    q = live._yahoo_snapshot("^GSPC")                     # index closing print: a regular quote vs yesterday
    assert q["session"] == "regular" and q["change"] == pytest.approx(50.0) and q["change_pct"] == pytest.approx(1.0)
    bars = []
    assert live._yahoo_snapshot("^GSPC") is None


class FakeFeed:
    status, error = "live", ""

    def __init__(self):
        self.asked: list[str] = []

    def quotes(self, symbols):
        self.asked = list(symbols)
        return {"^GSPC": {"symbol": "^GSPC", "price": 7000.0, "session": "regular", "received": 1.0}}


def test_app_live_and_intraday_endpoints(home, monkeypatch):
    from stockai.app.server import Api

    api = Api(config.load(home))
    api._live = FakeFeed()
    r = api.live({"ids": ["SPX,SPY,T10Y2Y,composite:x,"]})
    assert api._live.asked == ["^GSPC", "SPY"]   # FRED and composite ids never reach Yahoo
    assert set(r["quotes"]) == {"SPX"} and r["quotes"]["SPX"]["price"] == 7000.0
    assert "received" not in r["quotes"]["SPX"] and r["status"] == "live" and r["session_ko"]

    rows = [_bar(ny(2026, 12, 17, 9, 30), 700.0), _bar(ny(2026, 12, 17, 9, 31), 701.0)]
    monkeypatch.setattr(live, "intraday_bars", lambda sym, days=1: rows if sym == "SPY" else [])
    d = api.intraday({"id": ["SPY"]})
    assert d["symbol"] == "SPY" and d["date"] == "2026-12-17" and len(d["rows"]) == 2
    assert api.intraday({"id": ["SPX"]})["date"] is None
    with pytest.raises(ValueError):
        api.intraday({"id": ["T10Y2Y"]})
