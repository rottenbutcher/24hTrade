import json

import numpy as np
import pandas as pd
from conftest import synthetic_ohlcv

from stockai import config, defense, strategy
from stockai.paper import reset_account, won_value
from stockai.store import Store


def _ew_params(**kw) -> strategy.Params:
    base = dict(capital=1000, max_positions=3, entry_threshold=-1e9, exit_threshold=-1e9, max_hold_days=10**9,
                rebalance_band=0.5, fractional=True, commission=0.001, slippage_bps=0.0, cash_buffer=0.0)
    return strategy.Params(**{**base, **kw})


def test_fx_once_converts_capital_and_won_value():
    p = _ew_params(fx_fee=0.005)
    assert abs(p.opening_cash - 1000 / 1.005) < 1e-9 and p.fee == 0.001
    book = strategy.Book(cash=p.opening_cash)
    assert abs(won_value(book, book.cash, 1400.0, p) - book.cash * 1400 * 0.995) < 1e-6


def test_fx_per_trade_charges_every_side():
    p = _ew_params(fx_fee=0.005, fx_mode="per_trade")
    assert p.opening_cash == 1000 and abs(p.fee - 0.006) < 1e-12
    book = strategy.Book(cash=1000)
    trades = strategy.execute(book, [], ["A"], {"A": 10.0}, p, "2024-01-02")
    assert abs(trades[0]["cost"] - trades[0]["shares"] * 10.0 * 0.006) < 0.01


def test_exposure_zero_sells_everything_and_one_buys_back():
    p = _ew_params()
    book = strategy.Book(cash=1000)
    opens = {"A": 10.0, "B": 20.0, "C": 50.0}
    scores = dict.fromkeys(opens, 0.0)
    strategy.execute(book, *strategy.decide(scores, book, p, 1.0), opens, p, "d1", 1.0)
    assert len(book.positions) == 3
    assert strategy.decide(scores, book, p, 0.0)[1] == []  # no buys are proposed at zero exposure
    tr = strategy.execute(book, *strategy.decide(scores, book, p, 0.0), opens, p, "d2", 0.0)
    assert not book.positions and {t["side"] for t in tr} == {"SELL"}
    strategy.execute(book, *strategy.decide(scores, book, p, 1.0), opens, p, "d3", 1.0)
    assert len(book.positions) == 3
    tr = strategy.execute(book, *strategy.decide(scores, book, p, 0.5), opens, p, "d4", 0.5)
    invested = sum(pos.shares * opens[t] for t, pos in book.positions.items())
    assert abs(invested / book.equity(opens) - 0.5) < 0.01  # cut back proportionally, not liquidated


def test_parking_etf_holds_the_money_taken_out_of_stocks():
    p = _ew_params(parking="BIL")
    book = strategy.Book(cash=1000)
    opens = {"A": 10.0, "B": 20.0, "C": 50.0, "BIL": 91.0}
    scores = {"A": 0.0, "B": 0.0, "C": 0.0}
    strategy.execute(book, *strategy.decide(scores, book, p, 1.0), opens, p, "d1", 1.0)
    assert "BIL" not in book.positions
    strategy.execute(book, *strategy.decide(scores, book, p, 0.0), opens, p, "d2", 0.0)
    assert set(book.positions) == {"BIL"} and book.positions["BIL"].shares * 91 > 990
    strategy.execute(book, *strategy.decide(scores, book, p, 1.0), opens, p, "d3", 1.0)
    assert set(book.positions) == {"A", "B", "C"}


def test_defense_uses_only_earlier_closes():
    idx = pd.bdate_range("2020-01-01", periods=400)
    close = pd.Series(np.r_[np.linspace(100, 150, 300), np.linspace(150, 100, 100)], index=idx)
    dc = {**defense.DEFAULTS, "sma_days": 50}
    st = defense.state_after(close, dc)
    first_off = st.index[st["trend"] == 0][0]
    m = defense.session_multipliers(close, idx, dc)
    nxt = idx[idx.get_loc(first_off) + 1]
    assert m[first_off] == 1.0 and m[nxt] == 0.0  # the break is acted on at the next session's open
    # changing a later close never changes an earlier decision
    bumped = close.copy()
    bumped.iloc[-1] = 1e6
    assert (defense.session_multipliers(bumped, idx, dc).iloc[:-1] == m.iloc[:-1]).all()


def test_reset_applies_fx_and_signal_records_defense(home):
    s = config.load(home)
    Store(s.paths.db).upsert_ohlcv("SPY", synthetic_ohlcv(pd.bdate_range("2022-01-03", "2024-12-31"), seed=5, start=400.0))
    out = reset_account(s, capital=1000, after="2024-12-20")
    fee = float(s.cfg["strategy"]["fx_fee"])
    assert out["first_session_after"] == "2024-12-20" and abs(out["cash_after_conversion"] - 1000 / (1 + fee)) < 0.01
    book = json.loads((s.paths.paper / "book.json").read_text(encoding="utf-8"))
    assert book["fx_fee"] == fee and book["fx_mode"] == "once"
    st = defense.live_state(s, "2025-01-02")
    assert st["enabled"] and st["as_of"] == "2024-12-31" and 0.0 <= st["multiplier"] <= 1.0


def test_risk_off_keeps_a_share_and_lookback_ensemble_steps_down():
    days = pd.bdate_range("2020-01-01", periods=400)
    close = pd.Series(np.r_[np.linspace(100, 200, 300), np.linspace(200, 120, 100)], index=days)
    base = {**defense.DEFAULTS, "risk_off_exposure": 0.3}
    st = defense.state_after(close, base)
    assert st["trend"].iloc[250] == 1.0 and st["trend"].iloc[-1] == 0.3  # deep below the 200-day line: 30 % stays
    ens = defense.state_after(close, {**base, "trend_days": [50, 100, 200]})
    mid = ens["trend"].iloc[310]  # just turned down: below the 50-day line only
    assert abs(mid - (2 + 0.3) / 3) < 1e-9 and ens["trend"].iloc[-1] == 0.3
    assert ens["sma"].equals(st["sma"])  # the 200-day line is the one reported


def test_cheap_stand_in_lets_a_small_account_hold_a_partial_weight():
    from stockai.broker import apply_proxies

    prices = {"RSP": 212.0, "SCHX": 28.3, "SPYM": 84.3}
    w, used = apply_proxies({"RSP": 0.2}, 100.0, prices, {"RSP": "SCHX"})
    assert w == {"SCHX": 0.2} and used == {"RSP": "SCHX"}  # $20 → one $28 share
    w, used = apply_proxies({"RSP": 0.2}, 100.0, prices, {"RSP": "SPYM"})
    assert w == {"RSP": 0.2} and used == {}  # an $84 share does not fit a $20 slice
