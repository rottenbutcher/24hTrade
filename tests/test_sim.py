"""빠른 모의매매 (stockai.sim): the app's amount/period/strategy simulation."""

from __future__ import annotations

import pandas as pd
import pytest
from conftest import synthetic_ohlcv

from stockai import config, sim
from stockai.store import Store


@pytest.fixture()
def s(home):
    store = Store(config.load(home).paths.db)
    days = pd.bdate_range("2022-01-03", "2024-12-31")
    for i, t in enumerate(("SPY", "RSP", "QQQ")):
        store.upsert_ohlcv(t, synthetic_ohlcv(days, seed=300 + i, start=400.0))
    return config.load(home)


def test_options_list_rule_strategies(s):
    o = sim.options(s)
    ids = {x["id"]: x["ok"] for x in o["strategies"]}
    assert ids["spy"] and ids["qqq"] and ids["etf_momentum"]
    assert ids["champion"] is False  # no research champion in the test project: nothing to simulate quickly
    assert o["first"] == "2022-01-03" and o["capital"] > 0


def test_hold_spy_tracks_spy_and_defense_cuts_exposure(s):
    off = sim.simulate(s, "2023-01-01", "2024-12-31", 5000, "spy", use_defense=False)
    m = off["summary"]
    assert off["start"] >= "2023-01-02" and off["end"] == "2024-12-31" and m["trades"] >= 1
    assert abs(m["return"] - m["bench_return"]) < 0.05  # same ETF, only costs and the 2 % cash buffer differ
    assert all(r["exposure"] == 1.0 for r in off["equity"])
    on = sim.simulate(s, "2023-01-01", "2024-12-31", 5000, "spy", use_defense=True)
    assert all(0.0 <= r["exposure"] <= 1.0 for r in on["equity"])
    assert len(on["equity"]) == len(off["equity"]) and on["equity"][-1]["bench"] == off["equity"][-1]["bench"]


def test_bad_requests_say_why(s):
    with pytest.raises(ValueError, match="2일 이상"):
        sim.simulate(s, "2030-01-01", "2030-02-01", 1000, "spy")
    with pytest.raises(ValueError, match="모델 전략"):
        sim.simulate(s, "2023-01-01", "2023-06-30", 1000, "champion")
    with pytest.raises(ValueError, match="금액"):
        sim.simulate(s, "2023-01-01", "2023-06-30", 1, "spy")


def test_app_endpoint_and_composite_chart(s):
    from stockai.app.server import Api
    from stockai.coefficients import compute_base

    api = Api(s)
    r = api.simulate({"start": ["2024-01-01"], "end": ["2024-06-28"], "capital": ["1000"], "strategy": ["qqq"],
                      "defense": ["0"]})
    assert r["summary"]["end_value"] > 0 and r["equity"][0]["date"] >= "2024-01-01" and r["strategy"] == "qqq"
    compute_base(s)
    c = api.ohlcv({"id": ["composite:macro_risk"]})
    assert c["kind"] == "line" and c["rows"] and c["group"] == "composite"
    u = api.universe({})
    assert {m["group"] for m in u["macro"]} == {"macro"}


def test_split_in_stored_history_does_not_inflate_the_replay(s):
    """Stored prices are already split-adjusted, so a split on the way must not multiply the shares again."""
    store = Store(s.paths.db)
    store.upsert_actions("QQQ", pd.DataFrame({"dividends": [0.0], "stock_splits": [4.0]},
                                             index=[pd.Timestamp("2023-06-15")]))
    r = sim.simulate(s, "2023-01-01", "2023-12-29", 1000, "qqq", use_defense=False)
    eq = pd.Series([x["equity"] for x in r["equity"]])
    assert eq.pct_change().abs().max() < 0.2 and abs(r["summary"]["return"] - r["summary"]["bench_return"]) < 0.5
