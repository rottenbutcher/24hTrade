import numpy as np
import pandas as pd

from stockai import strategy
from stockai.model import feature_frame, target_values
from stockai.research import (
    DEFAULTS,
    deflated_sharpe,
    equal_weight_portfolio,
    gate_rules,
    mutate,
    seed_models,
)


def test_rebalance_band_moves_concentrated_book_to_equal_weight():
    p = strategy.Params(capital=10_000, max_positions=4, entry_threshold=-1e9, exit_threshold=-1e9,
                        max_hold_days=10**9, rebalance_band=0.5, fractional=True, commission=0.0, slippage_bps=0.0,
                        cash_buffer=0.0)
    book = strategy.Book(cash=0.0, positions={"A": strategy.Position("A", 100.0, 100.0, "d0")})  # 100% in A
    sells, buys = strategy.decide({"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}, book, p)
    assert sells == [] and sorted(buys) == ["B", "C", "D"]
    strategy.execute(book, sells, buys, {"A": 100.0, "B": 50.0, "C": 20.0, "D": 10.0}, p, "d1")
    prices = {"A": 100.0, "B": 50.0, "C": 20.0, "D": 10.0}
    weights = {t: pos.shares * prices[t] / book.equity(prices) for t, pos in book.positions.items()}
    assert set(weights) == {"A", "B", "C", "D"}
    assert all(abs(w - 0.25) < 0.01 for w in weights.values())


def test_rank_exit_and_whole_shares():
    p = strategy.Params(capital=1_000, max_positions=1, entry_threshold=-1e9, exit_threshold=-1e9,
                        max_hold_days=10**9, rank_exit=2)
    book = strategy.Book(cash=1_000.0, positions={"A": strategy.Position("A", 3, 300.0, "d0")})
    sells, _ = strategy.decide({"A": 0.1, "B": 0.3, "C": 0.2}, book, p)
    assert sells == ["A"]  # rank 3 > rank_exit 2
    assert strategy.Params().shares_for(950.0, 300.0) == 3
    assert strategy.Params(fractional=True).shares_for(950.0, 300.0) == 3.1666


def test_deflated_sharpe_penalises_many_trials():
    one = deflated_sharpe(0.06, 1260, 0.0, 3.0, 1, 0.0)
    many = deflated_sharpe(0.06, 1260, 0.0, 3.0, 2000, 0.03 ** 2)
    assert one > 0.95 and many < one
    assert deflated_sharpe(0.0, 1260, 0.0, 3.0, 1, 0.0) == 0.5


def test_gate_requires_every_rule():
    ew = {"cagr": 0.10, "max_drawdown": -0.20}
    good = {"metrics": {"ir": 0.8, "cagr": 0.15, "max_drawdown": -0.25}, "dsr": 0.97, "ic": 0.02,
            "holdout": {"active_return": 0.03, "ir": 0.5}}
    assert all(gate_rules(good, ew, 0.0, DEFAULTS).values())
    bad_holdout = {**good, "holdout": {"active_return": -0.01, "ir": -0.2}}
    assert not all(gate_rules(bad_holdout, ew, 0.0, DEFAULTS).values())
    assert not gate_rules({**good, "ic": -0.01}, ew, 0.0, DEFAULTS)["ranking_skill"]


def test_feature_sets_and_demeaned_target():
    frame = pd.DataFrame({"date": pd.to_datetime(["2024-01-02"] * 3 + ["2024-01-03"] * 3),
                          "ticker": list("ABCABC"), "own__r5": [0.1, 0.2, 0.3, 0.3, 0.2, 0.1],
                          "SPX__r5": [0.01] * 3 + [0.02] * 3, "y5": [0.01, 0.02, 0.03, 0.0, 0.0, 0.03]})
    out, cols = feature_frame(frame, ["own__r5", "SPX__r5"], "own_rank", {"A": "x", "B": "x", "C": "y"})
    assert "own__r5__xr" in cols and "SPX__r5" not in cols
    assert np.allclose(out["own__r5__xr"].iloc[:3], [1 / 3, 2 / 3, 1.0])
    d = target_values(frame, "d5")
    assert abs(d.iloc[:3].sum()) < 1e-12 and abs(d.iloc[3:].sum()) < 1e-12
    _, core = feature_frame(frame, ["own__r5", "SPX__r5"], "core", None)
    assert "SPX__r5" in core


def test_search_space_helpers():
    import random

    base = {"model": {}, "dataset": {"target_horizon": 5}, "strategy": {}}
    seeds = seed_models(base)
    assert seeds[0]["target"] == "y5" and len({str(s) for s in seeds}) == len(seeds)
    m = mutate(seeds[1], random.Random(0))
    assert m != seeds[1] and set(m) == set(seeds[1])
    ew = equal_weight_portfolio(42)
    assert ew["max_positions"] == 42 and ew["rebalance_band"] > 0


def test_research_run_end_to_end(home):
    from stockai import config
    from stockai.research import load_champion, run

    text = (home / "config.toml").read_text(encoding="utf-8")
    text = text.replace("folds = 5 ", "folds = 2 ").replace("test_days = 252", "test_days = 60")
    text = text.replace("holdout_days = 252", "holdout_days = 60\nmin_train_days = 150")
    text = text.replace('train_start = "2008-01-01"', 'train_start = "2022-01-01"')
    text = text.replace("min_history_days = 130", "min_history_days = 60")
    (home / "config.toml").write_text(text, encoding="utf-8")
    s = config.load(home)
    out = run(s, minutes=5, max_models=1, seed=0)
    assert out["models_tried"] == 1 and out["variants_tried"] >= 1 and out["rules_tried"] >= 1
    champ = load_champion(s)
    assert champ["kind"] in ("equal_weight", "model")
    assert (s.paths.outputs / "research" / "report.md").read_text(encoding="utf-8").startswith("# 자동 연구 리포트")
    s2 = config.load(home)  # champion overrides flow into the settings used by training and signals
    assert s2.cfg["_champion_id"] == champ["id"]
    assert s2.cfg["strategy"]["fractional"] is True


def test_research_screens_new_candidates(home):
    import json

    from stockai import config
    from stockai.research import run, seed_models, spec_id

    text = (home / "config.toml").read_text(encoding="utf-8")
    text = text.replace("folds = 5 ", "folds = 2 ").replace("test_days = 252", "test_days = 60")
    text = text.replace("holdout_days = 252", "holdout_days = 60\nmin_train_days = 150")
    text = text.replace('train_start = "2008-01-01"', 'train_start = "2022-01-01"')
    text = text.replace("min_history_days = 130", "min_history_days = 60")
    text = text.replace("screen_blocks = 2 ", "screen_blocks = 1 ")
    (home / "config.toml").write_text(text, encoding="utf-8")
    s = config.load(home)
    research_dir = s.paths.outputs / "research"
    research_dir.mkdir(parents=True, exist_ok=True)
    seeds = [spec_id(m) for m in seed_models({"model": {}, "dataset": {"target_horizon": 5}, "strategy": {}})]
    seeds += [spec_id(m) for m in seed_models(s.cfg)]
    (research_dir / "state.json").write_text(json.dumps({"n_trials": 0, "sr_sum": 0.0, "sr_sumsq": 0.0,
                                                         "holdout_looks": 0, "runs": 0, "tried_models": seeds}))
    out = run(s, minutes=5, max_models=6, seed=1)  # no untried seeds left: mutations/random specs get screened
    assert out["models_tried"] + out["models_screened_out"] == 6
    assert out["total_trials"] >= out["variants_tried"]
    assert "빠른 선별 탈락" in (research_dir / "report.md").read_text(encoding="utf-8")
