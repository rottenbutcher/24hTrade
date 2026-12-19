import numpy as np
import pandas as pd
from conftest import synthetic_ohlcv

from stockai import collect, config, rules, sources
from stockai.features import adjusted_ohlc, read_stock, total_return_factor
from stockai.store import Store


def test_total_return_factor_reinvests_net_dividend():
    idx = pd.bdate_range("2024-01-01", periods=4)
    close = pd.Series([100.0, 100.0, 98.0, 98.0], index=idx)  # price drops by the 2.0 dividend on day 3
    gross = pd.Series([0.0, 0.0, 2.0, 0.0], index=idx)
    f0 = total_return_factor(close, gross)
    assert np.isclose((close * f0).iloc[-1] / (close * f0).iloc[0], 1.0)  # untaxed: drop fully offset
    f15 = total_return_factor(close, gross * 0.85)
    assert np.isclose((close * f15).iloc[-1] / (close * f15).iloc[0], 98.0 / (100.0 - 1.7))  # 15 % of it is lost


def test_actions_roundtrip_and_after_tax_prices(home):
    s = config.load(home)
    store = Store(s.paths.db)
    t = s.tickers[0]
    raw = store.read_ohlcv(t)
    assert store.read_dividends(t) is None and "net_dividend" not in read_stock(store, t)
    ex = raw.index[300]
    store.upsert_actions(t, pd.DataFrame({"dividends": [1.0], "stock_splits": [0.0]}, index=[ex]))
    store.log_fetch(f"actions:{t}", "yahoo", rows=1)
    df = read_stock(store, t)
    assert np.isclose(df.loc[ex, "net_dividend"], 1.0 * (1 - Store.dividend_tax))
    a = adjusted_ohlc(df)
    jump = (a["close"] / df["close"]).loc[raw.index[299]] / (a["close"] / df["close"]).loc[ex]
    assert np.isclose(jump, 1 - 0.85 / df["close"].loc[raw.index[299]])


def test_collect_refetches_full_history_on_split(home, monkeypatch):
    s = config.load(home)
    store = Store(s.paths.db)
    for t in s.tradeables:
        store.log_fetch(f"actions:{t}", "yahoo")
    calls = []

    def fake_download(symbols, start, **_):
        calls.append((tuple(symbols), start))
        days = pd.bdate_range(start, "2024-12-31") if start > "2010" else pd.bdate_range("2022-01-03", "2024-12-31")
        out = {}
        for sym in symbols:
            df = synthetic_ohlcv(days, seed=1)
            df["dividends"], df["stock_splits"] = 0.0, 0.0
            if sym == s.tickers[0]:
                df.iloc[-1, df.columns.get_loc("stock_splits")] = 4.0
            out[sym] = df
        return out

    monkeypatch.setattr(sources, "yahoo_download", fake_download)
    monkeypatch.setattr(collect.sources, "fred_series", lambda *a, **k: pd.Series(dtype=float))
    collect.collect(s, only=set(s.tickers))
    default = s.cfg["data"].get("start", "2005-01-01")
    assert any(start == default and syms == (s.tickers[0],) for syms, start in calls)
    assert store.has_actions(s.tickers[0])


def test_rule_scores_are_point_in_time():
    idx = pd.bdate_range("2023-01-02", periods=300)
    closes = pd.DataFrame({t: 100 * np.exp(np.cumsum(np.random.default_rng(i).normal(0, 0.01, 300)))
                           for i, t in enumerate("ABCDEF")}, index=idx)
    div = pd.DataFrame(0.0, index=idx, columns=closes.columns)
    div.loc[idx[200], "A"] = 1.0
    panel = rules.Panel(closes, closes, closes, div)
    mom = rules.rule_scores({"rule": "momentum", "lookback": 63, "universe": "stock"}, panel, list("ABCDEF"), idx[250:])
    d = idx[260]
    assert np.isclose(mom.loc[d, "B"], closes["B"].loc[idx[259]] / closes["B"].loc[idx[259 - 63]] - 1)
    cap = rules.rule_scores({"rule": "div_capture", "lead": 2, "post": 0, "universe": "stock"}, panel, list("ABCDEF"),
                            idx[195:205])
    assert cap.loc[idx[198], "A"] > 0 and cap.loc[idx[199], "A"] > 0  # buy up to 2 sessions before the ex-date
    assert cap.loc[idx[200], "A"] == 0 and cap.loc[idx[197], "A"] == 0  # sold on the ex-date open
    assert (cap.drop(columns="A") == 0).all().all()
