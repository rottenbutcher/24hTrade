import json
import urllib.request

import pytest

from stockai import strategy


def test_costs_and_accounting():
    p = strategy.Params(capital=1_000_000, max_positions=2, entry_threshold=0.0, commission=0.001,
                        sell_tax=0.002, slippage_bps=0.0, cash_buffer=0.0)
    book = strategy.Book(cash=p.capital)
    sells, buys = strategy.decide({"A": 0.01, "B": 0.02, "C": -0.01}, book, p)
    assert sells == [] and buys == ["B", "A"]
    strategy.execute(book, sells, buys, {"A": 1000.0, "B": 2000.0}, p, "d1")
    assert set(book.positions) == {"A", "B"}
    assert book.cash >= 0
    strategy.end_of_day(book)
    # flat prices: selling everything must lose exactly the round-trip costs
    sells, buys = strategy.decide({"A": -1, "B": -1}, book, p)
    trades = strategy.execute(book, sells, buys, {"A": 1000.0, "B": 2000.0}, p, "d2")
    assert not book.positions
    loss = p.capital - book.cash
    assert loss > 0
    assert all(t["pnl"] < 0 for t in trades)


def test_exposure_limits_slots():
    p = strategy.Params(max_positions=4, entry_threshold=0.0)
    book = strategy.Book(cash=1e7)
    _, buys = strategy.decide({c: 0.01 for c in "ABCDEF"}, book, p, exposure=0.5)
    assert len(buys) == 2


def test_viewer_api(settings):
    from stockai.app.server import start_server
    from stockai.coefficients import compute_base

    compute_base(settings)
    httpd, url = start_server(settings)
    try:
        def get(path):
            with urllib.request.urlopen(url + path, timeout=30) as r:
                return r.status, r.read()

        status, body = get("")
        assert status == 200 and b"StockAI" in body
        status, body = get("vendor/lightweight-charts.standalone.production.js")
        assert status == 200 and len(body) > 100_000
        u = json.loads(get("api/universe")[1])
        assert len([x for x in u["stocks"] if not x.get("etf")]) == 4 and u["stocks"][0]["last"] is not None
        assert all(x["last"] is not None for x in u["stocks"] if x.get("etf"))
        o = json.loads(get("api/ohlcv?id=AAA")[1])
        assert o["kind"] == "candle" and len(o["rows"]) > 500
        c = json.loads(get("api/coefficients?id=AAA")[1])
        assert c["available"] and "semis" in c["stock"]["betas"]
        d = json.loads(get("api/dashboard")[1])
        assert d["tiles"]
        acct = json.loads(get("api/account")[1])
        assert acct["live"]["connected"] is False and acct["live"]["orders"] == [] and "paper" in acct
        h = json.loads(get("api/coef_history?id=AAA")[1])
        assert h["betas"] and len(h["betas"]["dates"]) >= 2 and "semis" in h["betas"]["betas"]
        assert json.loads(get("api/coef_history?id=SPX")[1])["betas"] is None
        with pytest.raises(urllib.error.HTTPError):
            get("../config.toml")
    finally:
        httpd.shutdown()
