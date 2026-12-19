from datetime import date

import numpy as np
import pandas as pd

from stockai import rules
from stockai.rules import Panel

RUNUP = {"rule": "div_runup", "lead": 10, "universe": "stock"}
MONTH = {"rule": "div_month", "universe": "stock"}


def make_panel(days: int = 800) -> Panel:
    """A pays every 63 sessions, B pays quarterly but its fifth ex-date comes 4 sessions early, C never pays."""
    idx = pd.bdate_range("2015-01-01", periods=days)
    rng = np.random.default_rng(0)
    closes = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (days, 3)), axis=0)), index=idx,
                          columns=["A", "B", "C"])
    div = pd.DataFrame(0.0, index=idx, columns=closes.columns)
    div.iloc[10::63, 0] = 0.6
    b = list(range(20, days, 63))
    b[4] -= 4
    div.iloc[b, 1] = 0.5
    return Panel(closes.shift(1).fillna(closes.iloc[0]), closes, closes.copy(), div)


def test_ex_schedule_predicts_from_past_ex_dates_only():
    panel = make_panel()
    idx = panel.closes.index
    ahead, amount = rules.ex_schedule(panel.net_div, idx)
    ex_a = np.flatnonzero(panel.net_div["A"].to_numpy() > 0)
    for e in ex_a[2:]:
        assert ahead["A"].iloc[e - 1] == 1 and ahead["A"].iloc[e - 10] == 10  # a regular schedule is exact
        assert amount["A"].iloc[e] == 0.6
    assert ahead["A"].iloc[: ex_a[1] + 1].isna().all()  # two ex-dates are needed before predicting
    assert ahead["C"].isna().all()
    # future dividends do not move today's prediction
    changed = panel.net_div.copy()
    changed.iloc[500:, :] = 0.0
    changed.iloc[505, 2] = 1.0
    later, _ = rules.ex_schedule(changed, idx)
    pd.testing.assert_frame_equal(ahead.iloc[:500], later.iloc[:500])


def test_runup_buys_before_the_predicted_ex_date_and_sells_the_session_before():
    panel = make_panel()
    cols, idx = list(panel.closes.columns), panel.closes.index
    sc = rules.rule_scores(RUNUP, panel, cols, idx)
    ex_a = np.flatnonzero(panel.net_div["A"].to_numpy() > 0)
    for e in ex_a[3:]:
        assert (sc["A"].iloc[e - 10: e - 1] > 0).all()  # held from the open 10 sessions ahead ...
        assert sc["A"].iloc[e - 11] == 0 and sc["A"].iloc[e - 1] == 0 and sc["A"].iloc[e] == 0  # ... sold the day before
        assert sc["A"].iloc[e - 10] > sc["A"].iloc[e - 2]  # the freshest window ranks first
    # B's early ex-date: the rule still sells the session before it, even though the schedule said 4 sessions more
    early = np.flatnonzero(panel.net_div["B"].to_numpy() > 0)[4]
    assert sc["B"].iloc[early - 1] == 0 and sc["B"].iloc[early] == 0 and sc["B"].iloc[early - 2] > 0
    assert (sc["C"].fillna(0) == 0).all()
    # an ex-date is used at most one session ahead (when it is announced); the predictions use only the past
    changed = Panel(panel.opens, panel.closes, panel.raw_close, panel.net_div.copy())
    changed.net_div.iloc[600:, :] = 0.0
    later = rules.rule_scores(RUNUP, changed, cols, idx)
    pd.testing.assert_frame_equal(sc.iloc[:599], later.iloc[:599])


def test_dividend_month_flags_the_month_predicted_by_the_schedule():
    panel = make_panel()
    cols, idx = list(panel.closes.columns), panel.closes.index
    sc = rules.rule_scores(MONTH, panel, cols, idx)
    per = idx.year * 12 + idx.month
    ex_a = np.flatnonzero(panel.net_div["A"].to_numpy() > 0)
    paid_months = set(per[ex_a])
    for m in sorted(set(per))[14:-1]:
        rows = sc.loc[per == m, "A"]
        assert rows.nunique() == 1  # held for the whole month
        predicted = any(m - lag in paid_months for lag in (3, 6, 9, 12))
        assert (rows.iloc[0] > 0) == predicted
    assert (sc["C"].dropna() == 0).all()


def test_live_runup_exit_and_rule_registry():
    out = rules.live_runup_exit({"A": 0.5, "B": 0.3, "C": 0.2}, date(2026, 12, 18),
                                {"A": "2026-12-21", "B": "2026-12-28", "Z": "2026-12-18"})
    assert out == {"A": 0.0, "B": 0.3, "C": 0.2}  # Friday → Monday's ex-date is the next session: sell now
    names = [s["rule"] for s in rules.rule_specs()]
    assert "div_runup" in names and "div_month" in names
    assert rules.horizon(RUNUP) == 9
    for spec in (RUNUP, MONTH):
        for port in rules.rule_portfolios(spec):
            assert rules.describe_rule(spec, port)
