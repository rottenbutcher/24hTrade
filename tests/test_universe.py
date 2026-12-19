from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from stockai import collect, config, rules, strategy, universe
from stockai.features import build_dataset
from stockai.model import backtest, every_nth_session, member_frame
from stockai.store import Store

WIKI = """<table id="constituents"><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th>
<th>GICS Sub-Industry</th><th>Headquarters Location</th><th>Date added</th><th>CIK</th><th>Founded</th></tr>
<tr><td>BRK.B</td><td>Berkshire Hathaway</td><td>Financials</td><td>x</td><td>y</td><td>2010-02-16</td><td>1</td><td>1839</td></tr>
<tr><td>AAPL</td><td>Apple Inc.</td><td>Information Technology</td><td>x</td><td>y</td><td>1982-11-30</td><td>2</td><td>1977</td></tr>
</table>"""


def test_parse_wikipedia_uses_yahoo_symbols_and_korean_sectors():
    rows = universe.parse_wikipedia(WIKI)
    assert [r["ticker"] for r in rows] == ["BRK-B", "AAPL"]
    assert rows[0]["sector"] == "금융" and rows[1]["sector"] == "정보기술"
    assert rows[0]["added"] == "2010-02-16" and rows[0]["removed"] == ""


def test_refresh_records_additions_and_removals(tmp_path):
    path = tmp_path / "sp500.csv"
    universe.write_file(path, [
        {"ticker": "AAPL", "name": "애플", "sector": "정보기술", "added": "1982-11-30", "removed": ""},
        {"ticker": "OLD", "name": "Old Co", "sector": "산업재", "added": "2001-01-02", "removed": ""},
    ])
    fetched = [{"ticker": "AAPL", "name": "Apple Inc.", "sector": "정보기술", "added": "1982-11-30", "removed": ""},
               {"ticker": "NEW", "name": "New Co", "sector": "소재", "added": "2026-12-15", "removed": ""}]
    out = universe.refresh(path, fetched, today=date(2026, 12, 19))
    assert out["added"] == ["NEW"] and out["removed"] == ["OLD"]
    rows = {r["ticker"]: r for r in universe.read_file(path)}
    assert rows["AAPL"]["name"] == "애플"  # names already in the file are kept
    assert rows["OLD"]["removed"] == "2026-12-19" and rows["NEW"]["added"] == "2026-12-15"
    # a broken parse (everything changed) is refused and the file is left alone
    with pytest.raises(ValueError):
        universe.refresh(path, [{"ticker": f"X{i}", "name": "", "sector": "", "added": "", "removed": ""}
                                for i in range(40)], today=date(2026, 12, 20))
    assert len(universe.read_file(path)) == 3


def _with_universe_file(home, rows) -> config.Settings:
    universe.write_file(home / "universe" / "sp500.csv", rows)
    text = (home / "config.toml").read_text(encoding="utf-8")
    start = text.index("\nstocks = [") + 1
    end = text.index("]\n", start) + 2
    text = text[:start] + 'stocks_file = "universe/sp500.csv"\n' + text[end:]
    (home / "config.toml").write_text(text, encoding="utf-8")
    return config.load(home)


def test_rows_exist_only_while_a_stock_was_an_index_member(home):
    s = _with_universe_file(home, [
        {"ticker": "AAA", "name": "에이", "sector": "금융", "added": "2023-06-01", "removed": ""},
        {"ticker": "BBB", "name": "비", "sector": "금융", "added": "", "removed": ""},
        {"ticker": "CCC", "name": "씨", "sector": "소재", "added": "1990-01-02", "removed": ""},
        {"ticker": "DDD", "name": "디", "sector": "소재", "added": "2010-01-04", "removed": "2024-06-03"},
    ])
    assert s.tickers == ["AAA", "BBB", "CCC"] and "DDD" in s.history_tickers
    ds = build_dataset(s, decision_date=date(2025, 1, 2))
    f = ds.frame
    assert f.loc[f["ticker"] == "AAA", "date"].min() >= pd.Timestamp("2023-06-01")
    assert f.loc[f["ticker"] == "DDD", "date"].max() < pd.Timestamp("2024-06-03")
    assert f.loc[f["ticker"] == "DDD", "date"].min() < pd.Timestamp("2023-01-01")  # former member keeps its past
    last = f[f["date"] == pd.Timestamp("2025-01-02")]
    assert set(last["ticker"]) == {"AAA", "BBB", "CCC"}
    recent = build_dataset(s, decision_date=date(2025, 1, 2), rows_from=date(2024, 12, 20))
    assert recent.frame["date"].min() >= pd.Timestamp("2024-12-20")
    same = recent.frame.set_index(["date", "ticker"]).loc[(pd.Timestamp("2024-12-23"), "BBB"), "own__resmom"]
    full = f.set_index(["date", "ticker"]).loc[(pd.Timestamp("2024-12-23"), "BBB"), "own__resmom"]
    assert np.isclose(same, full, equal_nan=True)  # features still use the whole history
    m = member_frame(s, pd.DatetimeIndex(["2023-01-03", "2024-07-01"]), ["AAA", "DDD", "SPY"])
    assert m["AAA"].tolist() == [False, True] and m["DDD"].tolist() == [True, False] and m["SPY"].all()


def test_equal_weight_champion_holds_the_equal_weight_etf(home):
    import json

    d = home / "outputs" / "research"
    d.mkdir(parents=True, exist_ok=True)
    (d / "champion.json").write_text(json.dumps({
        "id": "equal-weight", "kind": "equal_weight", "overrides": {"strategy": {"max_positions": 0}}}), encoding="utf-8")
    s = config.load(home)
    assert s.cfg["_champion_rule"] == {"rule": "hold", "universe": ["RSP"]}
    assert s.cfg["strategy"]["max_positions"] == 1
    idx = pd.bdate_range("2024-01-01", periods=5)
    panel = rules.Panel(opens=pd.DataFrame({"RSP": 1.0, "SPY": 1.0}, index=idx),
                        closes=pd.DataFrame({"RSP": 1.0, "SPY": 1.0}, index=idx),
                        raw_close=pd.DataFrame(index=idx), net_div=pd.DataFrame(index=idx))
    sc = rules.rule_scores(s.cfg["_champion_rule"], panel, rules.universe(s, ["RSP"]), idx[1:])
    assert list(sc.columns) == ["RSP"] and (sc == 1.0).all().all()


def test_zero_max_positions_means_equal_weight_over_scored_stocks():
    idx = pd.bdate_range("2024-01-01", periods=6)
    px = pd.DataFrame({"A": 10.0, "B": 20.0, "C": 40.0}, index=idx)
    scores = pd.DataFrame({"A": 0.0, "B": 0.0, "C": np.nan}, index=idx)
    scores.loc[idx[3]:, "C"] = 0.0  # C joins the index on day 4
    params = strategy.Params(capital=1000, max_positions=0, entry_threshold=-1e9, exit_threshold=-1e9,
                             max_hold_days=10**9, rebalance_band=0.5, fractional=True, commission=0, slippage_bps=0)
    eq, trades = backtest(scores, px, px, params)
    assert eq["cash"].iloc[0] < 1000 * 0.03  # fully invested in the 2 members, not 1/3 each of 3 slots
    assert {t["ticker"] for t in trades if t["side"] == "BUY"} == {"A", "B", "C"}


def test_training_stride_keeps_one_session_in_n():
    dates = pd.Series(pd.to_datetime(["2024-01-02"] * 3 + ["2024-01-03"] * 3 + ["2024-01-04"] * 3))
    keep = every_nth_session(dates.to_numpy(), 2)
    assert keep.tolist() == [True] * 3 + [False] * 3 + [True] * 3
    assert every_nth_session(dates.to_numpy(), 1).all()


def test_collector_drops_bars_when_an_id_changes_meaning(settings, monkeypatch):
    store = Store(settings.paths.db)
    assert store.last_date("AAA")
    monkeypatch.setattr(collect, "LEGACY_SYMBOLS", {"AAA": "^OLD"})
    monkeypatch.setattr(collect.sources, "yahoo_download", lambda symbols, start: {})
    collect.collect(settings, only={"AAA", "BBB"})
    assert store.last_date("AAA") is None and store.symbol_of("AAA") == "AAA"
    assert store.last_date("BBB") is not None  # unchanged ids keep their bars


def _fake_lookup(t):
    if t == "OTCX":
        raise ValueError("OTCX: 미국 거래소(나스닥·뉴욕) 상장 종목이 아닙니다 (PNK)")
    return {"ticker": t, "name": f"{t} Inc", "sector": "정보기술"}


def test_extra_stocks_join_from_the_day_added(home):
    """User-added stocks outside the index: tradable and collected from the day added, never in past backtests."""
    from stockai.universe import add_extra, remove_extra

    s = config.load(home)
    path = home / "universe" / "extra.csv"
    text = (home / "config.toml").read_text(encoding="utf-8")
    if "extra_file" not in text:
        (home / "config.toml").write_text(text.replace("[universe]\n", '[universe]\nextra_file = "universe/extra.csv"\n', 1),
                                          encoding="utf-8")
    s = config.load(home)
    index_rows = [r for r in s.universe_rows if not r.get("extra")]
    out = add_extra(path, index_rows, ["pltr", "AAA", "OTCX", "BRK.B"], "2024-12-20", find=_fake_lookup)
    assert out["added"] == ["PLTR", "BRK-B"] and "AAA" in out["skipped"] and "OTCX" in out["skipped"]
    assert add_extra(path, index_rows, ["PLTR"], "2024-12-21", find=_fake_lookup)["added"] == []
    s = config.load(home)
    assert "PLTR" in s.tickers and "PLTR" in s.registry() and "PLTR" in s.tradeables
    assert s.stock_name("PLTR") == "PLTR Inc"
    days = pd.bdate_range("2024-12-16", "2024-12-27")
    mask = universe.member_mask(s.membership["PLTR"], days)
    assert not mask[: "2024-12-19"].any() and mask["2024-12-20":].all()
    out = remove_extra(path, ["PLTR", "ZZZ"], date.today().isoformat())
    assert out["removed"] == ["PLTR"] and out["not_found"] == ["ZZZ"]
    s = config.load(home)
    assert "PLTR" not in s.tickers and "PLTR" in s.active_tickers  # still priced so a holding can be sold


def test_app_adds_extra_stock_and_pushes_only_that_file(home, monkeypatch):
    """The app's 추가 button: writes universe/extra.csv and commits just that file to the cloud repo."""
    import subprocess

    from stockai import universe
    from stockai.app.server import Api

    def git(*a, cwd=home):
        return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, encoding="utf-8", check=True).stdout

    text = (home / "config.toml").read_text(encoding="utf-8")
    if "extra_file" not in text:
        (home / "config.toml").write_text(text.replace("[universe]\n", '[universe]\nextra_file = "universe/extra.csv"\n', 1),
                                          encoding="utf-8")
    remote = home.parent / "remote.git"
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

    monkeypatch.setattr(universe, "lookup", _fake_lookup)
    monkeypatch.setattr("stockai.collect.collect", lambda settings, only=None, progress=None: {"ok": list(only or [])})
    api = Api(config.load(home))
    r = api.universe_add({"ticker": ["pltr"]})
    assert r["ok"] and r["ticker"] == "PLTR" and "클라우드 저장소에도 반영" in r["message"]
    assert "PLTR" in git("show", "main:universe/extra.csv", cwd=remote)
    assert git("show", "--name-only", "--format=", "main", cwd=remote).split() == ["universe/extra.csv"]
    assert not api.universe_add({"ticker": ["AAA"]})["ok"]
    r = api.universe_remove({"ticker": ["PLTR"]})
    assert r["ok"] and "클라우드 저장소에도 반영" in r["message"]
    row = [x for x in git("show", "main:universe/extra.csv", cwd=remote).splitlines() if x.startswith("PLTR,")][0]
    assert row.split(",")[-1]  # removal dated; the row stays as history
    assert "notes.txt" in git("status", "--porcelain")  # unrelated local changes were left alone
