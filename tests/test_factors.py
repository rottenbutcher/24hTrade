import math

import numpy as np
import pandas as pd
import pytest

from stockai import coefficients, factors, rules
from stockai.rules import Panel

SPEC = {"rule": "multifactor", "universe": "stock"}


def make_panel(n: int = 30, days: int = 1500, seed: int = 0) -> tuple[Panel, np.ndarray]:
    """Stocks with known betas (0.5 → 1.5) and idiosyncratic risk rising with the column number."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=days)
    mkt = rng.normal(0.0003, 0.01, days)
    betas = np.linspace(0.5, 1.5, n)
    noise = rng.normal(0, 0.01, (days, n)) * np.linspace(0.5, 2.0, n)[None, :]
    rets = mkt[:, None] * betas[None, :] + noise
    cols = [f"S{i:02d}" for i in range(n)]
    closes = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=cols)
    opens = closes.shift(1).fillna(closes.iloc[0])
    vol = pd.DataFrame(rng.integers(100_000, 200_000, (days, n)).astype(float), index=idx, columns=cols)
    div = pd.DataFrame(0.0, index=idx, columns=cols)
    div.iloc[::63, : n // 2] = 0.5  # half of them pay a quarterly dividend
    return Panel(opens, closes, closes.copy(), div, vol), betas


def spearman(a, b) -> float:
    return float(pd.Series(np.asarray(a)).rank().corr(pd.Series(np.asarray(b)).rank()))


@pytest.mark.parametrize("blend", list(factors.BLENDS))
def test_scores_use_only_data_before_the_open(blend):
    panel, _ = make_panel()
    cols, idx = list(panel.closes.columns), panel.closes.index
    spec = {**SPEC, "blend": blend}
    before = rules.rule_scores(spec, panel, cols, idx)
    cut = idx[1300]
    later = idx >= cut
    rng = np.random.default_rng(9)
    shock = np.exp(rng.normal(0, 0.05, (int(later.sum()), len(cols))).cumsum(axis=0))
    changed = Panel(panel.opens.copy(), panel.closes.copy(), panel.raw_close.copy(), panel.net_div.copy(),
                    panel.volume.copy())
    for f in (changed.opens, changed.closes, changed.raw_close):
        f.loc[later] = f.loc[later].to_numpy() * shock
    changed.volume.loc[later] = changed.volume.loc[later].to_numpy() * rng.uniform(0.1, 20, shock.shape)
    changed.net_div.loc[later] = 3.0
    after = rules.rule_scores(spec, changed, cols, idx)
    assert before.loc[:cut].notna().any().any()
    pd.testing.assert_frame_equal(before.loc[:cut], after.loc[:cut])  # the cut day itself uses closes before it
    assert not before.loc[idx[1310]:].equals(after.loc[idx[1310]:])


def test_factor_directions_and_definitions():
    panel, betas = make_panel()
    cols, idx = list(panel.closes.columns), panel.closes.index
    prep = factors.prepare(panel, cols, idx)
    last = idx[-1]
    c = prep.chars
    assert spearman(-c["lowbeta"].loc[last], betas) > 0.8          # BAB beta recovers the true betas
    assert spearman(c["lowvol"].loc[last], -np.arange(len(cols))) > 0.8  # riskier columns score lower
    assert (c["high52"].loc[last] <= 1 + 1e-12).all()
    t = idx.get_loc(last)
    p = panel.closes["S03"]
    assert math.isclose(c["mom12_1"].loc[last, "S03"], math.log(p.iloc[t - 22] / p.iloc[t - 253]))
    dy = c["divyield"].loc[last]
    assert (dy[cols[: len(cols) // 2]] > 0).all() and (dy[cols[len(cols) // 2:]] == 0).all()
    z = factors.rank_z(c["lowvol"]).loc[last]
    assert math.isclose(z.mean(), 0.0, abs_tol=1e-12) and abs(z.std(ddof=0) - 1) < 0.05


def test_announcement_return_finds_the_news_day_and_ignores_market_wide_volume():
    n, days = 30, 400
    idx = pd.bdate_range("2020-01-01", periods=days)
    cols = [f"S{i:02d}" for i in range(n)]
    r = np.zeros((days, n))
    news, crowd = 300, 320
    r[news, 0] = math.log(1.08)  # stock 0 jumps 8 % on its news day ...
    closes = pd.DataFrame(100 * np.exp(r.cumsum(axis=0)), index=idx, columns=cols)
    vol = pd.DataFrame(100_000.0, index=idx, columns=cols)
    vol.iloc[news, 0] *= 10      # ... on ten times its usual volume
    vol.iloc[crowd] *= 5         # and everybody trades heavily on an index-rebalancing day
    div = pd.DataFrame(0.0, index=idx, columns=cols)
    chars = factors.characteristics(closes, closes, vol, div)
    expected = math.log(1.08) * (1 - 1 / n)  # market-adjusted (the equal-weight market moved 1/n of it)
    assert math.isclose(chars["ear"].iloc[news + 5, 0], expected, rel_tol=1e-9)
    assert math.isclose(chars["ear"].iloc[crowd + 5, 0], expected, rel_tol=1e-9)  # the crowd day is not news
    assert chars["ear"].iloc[news, 0] == 0  # decided before the news day's close: not known yet
    assert chars["ear"].iloc[news + factors.EAR_WINDOW + 2, 0] == 0  # a quarter later it has rolled off


def test_ic_weights_are_walk_forward_and_floored():
    idx = pd.bdate_range("2015-01-01", periods=1400)
    rng = np.random.default_rng(3)
    fwd = pd.DataFrame(rng.normal(size=(len(idx), 40)), index=idx)
    w = factors.ic_weights({"good": fwd.copy(), "bad": -fwd}, fwd)
    warm = factors.IC_MIN + factors.IC_HORIZON - 1
    assert (w.iloc[:warm] == 1.0).all().all()  # equal weights until a year of ICs has been observed
    assert math.isclose(w["good"].iloc[-1], 1.0) and w["bad"].iloc[-1] == 0.0


def test_non_members_neither_score_nor_shape_the_ranking():
    panel, _ = make_panel()
    cols, idx = list(panel.closes.columns), panel.closes.index
    joined = idx[1000]
    membership = {"S00": [(joined, None)]}
    spec = {**SPEC, "blend": "equal"}
    with_m = rules.rule_scores(spec, panel, cols, idx, membership=membership)
    without = rules.rule_scores(spec, panel, cols[1:], idx)
    early = idx < joined
    assert with_m.loc[early, "S00"].isna().all() and with_m.loc[~early, "S00"].notna().any()
    pd.testing.assert_frame_equal(with_m.loc[early, cols[1:]], without.loc[early])


def test_rule_integration_and_panel_without_volume():
    specs = [s for s in rules.rule_specs() if s["rule"] == "multifactor"]
    assert {s["blend"] for s in specs} == set(factors.BLENDS)
    ports = rules.rule_portfolios(specs[0])
    assert [p["max_positions"] for p in ports] == [10, 25, 50]
    assert "멀티팩터" in rules.describe_rule(specs[0], ports[0]) and rules.horizon(specs[0]) == 20
    panel, _ = make_panel(days=600)
    old = Panel(panel.opens, panel.closes, panel.raw_close, panel.net_div)  # older callers: no volume
    sc = rules.rule_scores({**SPEC, "blend": "equal"}, old, list(old.closes.columns), old.closes.index[-5:])
    assert sc.notna().all().all()


def test_snapshot_and_base_coefficients_carry_style_percentiles(settings):
    snap = factors.snapshot(settings)
    assert set(snap["stocks"]) == set(settings.tickers)
    row = snap["stocks"][settings.tickers[0]]
    assert set(row["pct"]) == {f.id for f in factors.FACTORS}
    vals = [v for v in row["pct"].values() if v is not None]
    assert vals and all(0 <= v <= 100 for v in vals)
    assert row["composite"] is not None and 1 <= row["rank"] <= row["n"]
    assert snap["factors"]["lowbeta"]["reference"].startswith("Frazzini")
    base = coefficients.compute_base(settings, write=False)
    assert set(base["styles"]["stocks"]) == set(settings.tickers)


def test_daily_refresh_updates_only_the_style_percentiles(settings):
    import json

    out = settings.paths.coefficients
    assert coefficients.refresh_styles(settings) is False  # nothing computed yet: leave it to the weekly run
    out.mkdir(parents=True, exist_ok=True)
    (out / "base.json").write_text(json.dumps({"as_of": "old", "styles": None}), encoding="utf-8")
    (out / "current.json").write_text(json.dumps({"as_of": "old", "exposure": 0.5}), encoding="utf-8")
    assert coefficients.refresh_styles(settings) is True
    for name in ("base.json", "current.json"):
        d = json.loads((out / name).read_text(encoding="utf-8"))
        assert d["as_of"] == "old" and set(d["styles"]["stocks"]) == set(settings.tickers)
    assert json.loads((out / "current.json").read_text(encoding="utf-8"))["exposure"] == 0.5


def test_study_runs_and_reports(settings):
    res = factors.study(settings, start="2023-06-01")
    names = [b["name"] for b in res["books"]]
    assert any("멀티팩터" in n for n in names) and any("균등보유" in n for n in names)
    mf = next(b for b in res["books"] if b["kind"].startswith("multifactor"))
    assert {"plain", "defended"} <= set(mf) and "2022" in mf["plain"]["years"]
    md = factors.render_study(res)
    assert "근거 문헌" in md and "하락장 방어" in md


def test_scores_are_held_for_the_month_and_leavers_drop_at_once():
    panel, _ = make_panel(days=900)
    cols, idx = list(panel.closes.columns), panel.closes.index
    left = idx[700]
    membership = {"S05": [(None, left)]}
    sc = rules.rule_scores({**SPEC, "blend": "equal"}, panel, cols, idx, membership=membership)
    month = sc.loc[(idx.year == idx[650].year) & (idx.month == idx[650].month), cols[1:5]]
    assert month.notna().all().all() and (month.nunique() == 1).all()  # one score per stock per month
    assert sc.loc[idx[699], "S05"] == sc.loc[idx[699], "S05"] and sc.loc[left:, "S05"].isna().all()
