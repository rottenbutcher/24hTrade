import numpy as np
import pandas as pd

from stockai.features import stock_features
from stockai.model import label_scale, neutralize, recency_weights, smooth, target_values
from stockai.research import describe, model_overrides, mutate, normalize_model, seed_models


def _panel(days=30, names=12, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=days)
    f = pd.DataFrame([(d, f"T{i}") for d in dates for i in range(names)], columns=["date", "ticker"])
    f["own__beta120"] = rng.normal(1, 0.3, len(f))
    f["own__vol60"] = rng.uniform(0.15, 0.6, len(f))
    f["y20"] = rng.normal(0, 0.08, len(f))
    return f


def test_rank_and_risk_targets():
    f = _panel()
    g = target_values(f, "g20")
    by_day = g.groupby(f["date"])
    assert by_day.mean().abs().max() < 1e-9 and 0.8 < by_day.std().median() < 1.2
    assert (g.groupby(f["date"]).rank() == f["y20"].groupby(f["date"]).rank()).all()  # same order as the return
    s = target_values(f, "s20")
    assert s.groupby(f["date"]).mean().abs().max() < 2.0
    assert 0.02 < label_scale(f, "g20", g) < 0.2 and label_scale(f, "d20", f["y20"]) == 1.0


def test_neutralize_removes_beta_exposure_and_keeps_level():
    f = _panel()
    pred = 0.02 * f["own__beta120"].to_numpy() + np.random.default_rng(1).normal(0, 0.001, len(f)) + 0.01
    out = neutralize(f, pred, 1.0)
    corr = pd.Series(out).groupby(f["date"]).apply(lambda x: np.corrcoef(x, f.loc[x.index, "own__beta120"])[0, 1])
    assert corr.abs().max() < 1e-6
    assert np.allclose(pd.Series(out).groupby(f["date"]).mean(), pd.Series(pred).groupby(f["date"]).mean())
    assert np.allclose(neutralize(f, pred, 0.0), pred)


def test_smoothing_uses_past_predictions_only():
    f = _panel(days=20, names=3)
    pred = np.random.default_rng(2).normal(size=len(f))
    a = smooth(f, pred, 5)
    later = f["date"] > f["date"].unique()[9]
    changed = pred.copy()
    changed[later.to_numpy()] += 10
    b = smooth(f, changed, 5)
    assert np.allclose(a[~later.to_numpy()], b[~later.to_numpy()]) and not np.allclose(a, b)
    assert np.allclose(smooth(f, pred, 1), pred)


def test_recency_weights():
    d = pd.Series(pd.bdate_range("2020-01-01", periods=600))
    w = recency_weights(d, 252)
    assert abs(w.mean() - 1) < 1e-9 and w[-1] > 1.5 * w[-300] and recency_weights(d, 0) is None


def test_new_stock_features_are_trailing():
    n = 400
    idx = pd.bdate_range("2022-01-03", periods=n)
    rng = np.random.default_rng(3)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=idx)
    df = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "adj_close": close,
                       "volume": 1e6, "dividend": 0.0, "split": 0.0}, index=idx)
    bench = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.008, n))), index=idx)
    full = stock_features(df, bench)
    cut = stock_features(df.iloc[:300], bench.iloc[:300])
    cols = ["own__mom12_1", "own__rmom60", "own__id60", "own__skew60", "own__ivol60", "own__resmom"]
    assert full[cols].iloc[299].notna().all()
    assert np.allclose(full[cols].iloc[:300].to_numpy(), cut[cols].to_numpy(), equal_nan=True)


def test_new_spec_keys_flow_into_overrides():
    import random

    seeds = seed_models({"model": {}, "dataset": {"target_horizon": 5}, "strategy": {}})
    new = [s for s in seeds if s["target"].startswith(("g", "s"))]
    assert new and all(set(normalize_model(s)) == set(seeds[0]) for s in seeds)
    old = {k: v for k, v in seeds[1].items() if k not in ("half_life", "neutralize", "smooth")}
    assert set(mutate(old, random.Random(1))) == set(seeds[0])
    o = model_overrides(new[0])["model"]
    assert o["smooth"] == new[0]["smooth"] and o["neutralize"] == new[0]["neutralize"]
    assert "평활" in describe(new[0], {"max_positions": 5, "rank_exit": 10, "rebalance_band": 0.5})
