"""내 종목 칸 (stockai.picks): the user's own stocks get a share of the live budget, held above their 200-day line."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stockai import config, picks, strategy
from stockai.broker import plan_orders
from stockai.store import Store

BC = {"budget_usd": 100, "limit_buffer": 0.0, "drift_band": 0.2, "fill_whole_shares": True}


def _series(values, start="2023-01-02"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_trend_state_needs_history_and_does_not_flip_inside_the_band():
    up = _series(np.linspace(50, 100, 260))
    st = picks.trend_state(up, 200, 0.02)
    assert st["eligible"] and st["hold"] and st["gap"] > 0
    down = _series(np.linspace(100, 50, 260))
    assert not picks.trend_state(down, 200, 0.02)["hold"]
    short = picks.trend_state(up.iloc[:150], 200, 0.02)
    assert not short["eligible"] and not short["hold"] and "150거래일" in short["reason"]
    # flat at the line, then 1 % under it: inside the 2 % band, so still held
    flat = _series([100.0] * 250 + [99.0] * 5)
    assert picks.trend_state(flat, 200, 0.02)["hold"]
    # 3 % under it: out; back 1 % over it: still out until it clears the band
    out = _series([100.0] * 250 + [96.0] * 10 + [100.5] * 3)
    assert not picks.trend_state(out, 200, 0.02)["hold"]


@pytest.fixture()
def s(home):
    st = config.load(home)
    store = Store(st.paths.db)
    days = pd.bdate_range("2022-01-03", "2024-12-31")
    trend = {"AAA": np.linspace(20, 40, len(days)), "BBB": np.linspace(40, 20, len(days)),
             "CCC": np.linspace(10, 30, len(days))}
    for t, close in trend.items():
        store.upsert_ohlcv(t, pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                                            "adj_close": close, "volume": 1e5}, index=days))
    return st


def fake_find(t):
    return {"ticker": t, "name": f"{t} Inc.", "sector": "정보기술"}


def test_add_and_remove_keep_the_list_and_collect_outside_stocks(s):
    out = picks.add_pick(s, "aaa", "2024-12-20", find=fake_find)
    assert out["added"] == "AAA" and out["files"] == ["universe/picks.csv"] and not out["extra_added"]
    assert picks.add_pick(s, "AAA", "2024-12-20", find=fake_find)["added"] is None  # already there
    out = picks.add_pick(s, "ZZZZ", "2024-12-20", find=fake_find)  # outside the index: also an extra stock
    assert out["extra_added"] and out["files"] == ["universe/extra.csv", "universe/picks.csv"]
    assert "ZZZZ" in config.load(s.paths.home).tradeables
    assert [r["ticker"] for r in picks.read_picks(s)] == ["AAA", "ZZZZ"]
    assert picks.remove_pick(s, "zzzz", "2024-12-23")["removed"] == "ZZZZ"
    assert [r["ticker"] for r in picks.read_picks(s)] == ["AAA"]
    assert picks.remove_pick(s, "QQQQ", "2024-12-23")["removed"] is None


def test_evaluate_holds_the_rising_picks_in_equal_amounts(s):
    for t in ("AAA", "BBB", "CCC"):
        picks.add_pick(s, t, "2024-12-20", find=fake_find)
    ev = picks.evaluate(s, "2024-12-31")
    assert ev["share"] == pytest.approx(0.3) and ev["as_of"] == "2024-12-30"  # data before the decision date only
    rows = {r["ticker"]: r for r in ev["rows"]}
    assert rows["AAA"]["hold"] and rows["CCC"]["hold"] and not rows["BBB"]["hold"]
    assert ev["order"][0] == "CCC"  # furthest above its line first (fill priority)
    assert ev["weights"] == {"AAA": 0.5, "CCC": 0.5}
    assert picks.evaluate(config.load(s.paths.home))["rows"]  # no date: the latest data


def _sig(exposure, sleeve):
    return {"decision_date": "2024-12-23", "exposure": exposure, "ranking": [{"ticker": "DDD", "score": 1.0}],
            "picks": sleeve}


def test_broker_keeps_the_sleeve_inside_its_share_of_the_budget(s):
    sleeve = {"share": 0.3, "rows": [{"ticker": "AAA"}, {"ticker": "CCC"}, {"ticker": "BBB"}],
              "weights": {"AAA": 0.5, "CCC": 0.5}, "order": ["CCC", "AAA"]}
    prices = {"DDD": 20.0, "AAA": 25.0, "CCC": 12.0, "BBB": 9.0}
    book = strategy.Book(cash=1000.0)
    plan = plan_orders(s, _sig(1.0, sleeve), book, {}, 100.0, prices, BC)
    buys = {o["ticker"]: o["qty"] for o in plan["orders"] if o["side"] == "BUY"}
    assert "BBB" not in buys  # under its 200-day line: waits in cash
    sleeve_value = sum(q * prices[t] for t, q in buys.items() if t in ("AAA", "CCC"))
    assert 0 < sleeve_value <= 30.0 + 1e-9 and sum(q * prices[t] for t, q in buys.items()) <= 100.0
    assert plan["picks"] == {"share": 0.3, "budget_usd": 30.0, "hold": ["CCC", "AAA"], "waiting": ["BBB"]}

    # low exposure: whole shares round to zero, so one share each fills in priority order, still capped at $30
    plan = plan_orders(s, _sig(0.2, sleeve), book, {}, 100.0, prices, BC)
    buys = {o["ticker"]: o["qty"] for o in plan["orders"] if o["side"] == "BUY"}
    assert buys.get("CCC") == 1 and sum(q * prices[t] for t, q in buys.items() if t in ("AAA", "CCC")) <= 30.0

    # a held pick that fell under its line (weight 0) is sold; an empty list gives the champion the whole budget
    held = {"BBB": {"qty": 2, "orderable": 2, "avg_price": 10, "price": 9, "exchange": "NASD"}}
    plan = plan_orders(s, _sig(1.0, sleeve), book, held, 80.0, prices, BC)
    assert ("SELL", "BBB", 2) in [(o["side"], o["ticker"], o["qty"]) for o in plan["orders"]]
    plan = plan_orders(s, _sig(1.0, {"share": 0.3, "rows": [], "weights": {}, "order": []}), book, {}, 100.0,
                       prices, BC)
    assert plan["picks"] is None and {o["ticker"] for o in plan["orders"]} == {"DDD"}


def test_signal_carries_the_sleeve(s, monkeypatch):
    from stockai import signals

    picks.add_pick(s, "AAA", "2024-12-20", find=fake_find)
    out = signals._picks(s, pd.Timestamp("2024-12-31").date())
    assert out["rows"][0]["ticker"] == "AAA" and out["weights"] == {"AAA": 1.0}
    monkeypatch.setattr(picks, "evaluate", lambda *a, **k: 1 / 0)
    assert "ZeroDivisionError" in signals._picks(s, pd.Timestamp("2024-12-31").date())["error"]


def test_app_adds_and_removes_picks_and_publishes_only_those_files(s, monkeypatch):
    import subprocess

    from stockai import universe
    from stockai.app.server import Api

    home = s.paths.home

    def git(*a, cwd=home):
        return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, encoding="utf-8", check=True).stdout

    remote = home.parent / f"remote-{home.name}.git"  # pytest shares home.parent between tests
    git("init", "-q", "--bare", "-b", "main", str(remote), cwd=home.parent)
    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (home / ".gitignore").write_text("data/\nlogs/\noutputs/\n", encoding="utf-8")
    git("add", "config.toml", ".gitignore")
    git("commit", "-q", "-m", "init")
    git("remote", "add", "origin", str(remote))
    git("push", "-q", "origin", "main")
    (home / "notes.txt").write_text("local edit that must not be pushed", encoding="utf-8")

    monkeypatch.setattr(universe, "lookup", fake_find)
    monkeypatch.setattr("stockai.collect.collect", lambda settings, only=None, progress=None: {"ok": list(only or [])})
    api = Api(config.load(home))
    r = api.picks_add({"ticker": ["aaa"]})  # an index member: only the picks file changes
    assert r["ok"] and "클라우드 저장소에도 반영" in r["message"]
    assert git("show", "--name-only", "--format=", "main", cwd=remote).split() == ["universe/picks.csv"]
    r = api.picks_add({"ticker": ["pltr"]})  # outside the index: the extra list and the picks list, one commit
    assert r["ok"] and "추가 종목 목록" in r["message"]
    assert sorted(git("show", "--name-only", "--format=", "main", cwd=remote).split()) == \
        ["universe/extra.csv", "universe/picks.csv"]
    assert not api.picks_add({"ticker": ["AAA"]})["ok"]
    assert api.universe({})["picks"] == ["AAA", "PLTR"]
    view = api.account({})["picks"]
    assert view["budget_usd"] == 30.0 and {r["ticker"] for r in view["rows"]} == {"AAA", "PLTR"}
    assert next(r for r in view["rows"] if r["ticker"] == "AAA")["hold"]
    r = api.picks_remove({"ticker": ["PLTR"]})
    assert r["ok"] and [x["ticker"] for x in picks.read_picks(s)] == ["AAA"]
    assert "PLTR" in config.load(home).tradeables  # still collected and tradeable, so a held share can be sold
    assert not api.picks_remove({"ticker": ["PLTR"]})["ok"]
    assert "notes.txt" in git("status", "--porcelain")
