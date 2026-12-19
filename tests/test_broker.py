import json
from datetime import UTC, datetime

import pytest

from stockai import broker, config, strategy
from stockai.broker import KisClient, KisError, client_from_env, plan_orders, run_broker

OPEN_NOW = datetime(2024, 12, 23, 15, 30, tzinfo=UTC)  # Monday 10:30 New York time


class FakeResp:
    def __init__(self, data, headers=None, status=200):
        self._data, self.headers, self.status_code, self.content = data, headers or {"tr_cont": "D"}, status, b"x"

    def json(self):
        return self._data


class FakeKis:
    """Answers like the KIS REST API for the calls the bridge makes."""

    def __init__(self, prices, exchanges, holdings=None, cash=20000.0):
        self.prices, self.exchanges, self.holdings, self.cash = prices, exchanges, holdings or {}, cash
        self.calls, self.orders, self.placed = [], [], []

    def request(self, method, url, headers=None, params=None, json=None, timeout=None):
        path = url.split(":29443")[-1].split(":9443")[-1]
        self.calls.append((method, path, (headers or {}).get("tr_id"), params, json))
        if path == "/oauth2/tokenP":
            return FakeResp({"access_token": "tok", "access_token_token_expired": "2099-01-01 00:00:00"})
        if path.endswith("/quotations/price"):
            sym, ex = params["SYMB"], params["EXCD"]
            ok = {"NAS": "NASD", "NYS": "NYSE", "AMS": "AMEX"}[ex] == self.exchanges.get(sym, "NASD")
            return FakeResp({"rt_cd": "0", "output": {"last": str(self.prices[sym]) if ok and sym in self.prices else ""}})
        if path.endswith("/inquire-balance"):
            ex = params["OVRS_EXCG_CD"]
            rows = [{"ovrs_pdno": t, "ovrs_cblc_qty": str(q), "ord_psbl_qty": str(q), "pchs_avg_pric": "10",
                     "now_pric2": str(self.prices.get(t, 10)), "ovrs_excg_cd": ex}
                    for t, q in self.holdings.items() if self.exchanges.get(t, "NASD") == ex]
            return FakeResp({"rt_cd": "0", "output1": rows, "output2": {}})
        if path.endswith("/inquire-psamount"):
            return FakeResp({"rt_cd": "0", "output": {"ord_psbl_frcr_amt": f"{self.cash:.2f}"}})
        if path.endswith("/inquire-ccnl"):
            return FakeResp({"rt_cd": "0", "output": [{"odno": "0001", "pdno": t, "ft_ord_qty": "1"} for t in self.placed]})
        if path.endswith("/trading/order"):
            self.orders.append((headers["tr_id"], json))
            return FakeResp({"rt_cd": "0", "msg1": "주문 전송 완료", "output": {"ODNO": f"{len(self.orders):04d}", "ORD_TMD": "103001"}})
        raise AssertionError(f"unexpected call {path}")


def _client(fake, mode="mock"):
    return KisClient(mode, "APPKEY-SECRET-VALUE", "APPSECRET-VALUE", "50123456-01", session=fake, min_interval=0)


def _signal(s, tickers, exposure=1.0, day="2024-12-23", score=0.05):
    sig = {"decision_date": day, "exposure": exposure, "champion": "test",
           "ranking": [{"ticker": t, "score": score} for t in tickers]}
    (s.paths.signals / "latest.json").write_text(json.dumps(sig), encoding="utf-8")
    return sig


def test_mock_client_uses_v_tr_ids_and_limit_orders():
    fake = FakeKis({"AAPL": 200.0}, {"AAPL": "NASD"})
    c = _client(fake)
    assert "SECRET" not in repr(c) and c.tr("buy") == "VTTT1002U" and c.tr("sell") == "VTTT1006U"
    c.order("BUY", "AAPL", "NASD", 3, 201.0)
    c.order("SELL", "AAPL", "NASD", 1, 199.0)
    (tr1, b1), (tr2, b2) = fake.orders
    assert (tr1, tr2) == ("VTTT1002U", "VTTT1006U")
    assert b1["ORD_DVSN"] == "00" and b1["ORD_QTY"] == "3" and b1["OVRS_ORD_UNPR"] == "201.00" and b1["SLL_TYPE"] == ""
    assert b2["SLL_TYPE"] == "00" and b1["CANO"] == "50123456" and b1["ACNT_PRDT_CD"] == "01"
    assert _client(FakeKis({}, {}), mode="live").tr("buy") == "TTTT1002U"


def test_plan_mirrors_paper_weights_in_whole_shares(home):
    s = config.load(home)
    tickers = s.tickers[:4]
    sig = _signal(s, tickers)
    prices = {t: 50.0 + 10 * i for i, t in enumerate(tickers)}
    params = strategy.Params.from_cfg(s.cfg)
    plan = plan_orders(s, sig, strategy.Book(cash=params.capital), {}, 5000.0,
                       prices, {"budget_usd": 5000, "limit_buffer": 0.005, "drift_band": 0.2})
    buys = plan["orders"]
    assert buys and all(o["side"] == "BUY" and isinstance(o["qty"], int) for o in buys)
    assert sum(o["value"] for o in buys) <= 5000
    w = {o["ticker"]: o["qty"] * o["ref_price"] / 5000 for o in buys}
    assert max(w.values()) - min(w.values()) < 0.05  # equal targets, rounded to whole shares


def test_zero_exposure_sells_strategy_holdings_only(home):
    s = config.load(home)
    t = s.tickers[0]
    sig = _signal(s, [t], exposure=0.0)
    plan = plan_orders(s, sig, strategy.Book(cash=1000), {t: {"qty": 7, "orderable": 7, "avg_price": 10, "price": 12,
                       "exchange": "NASD"}, "ZZZZ": {"qty": 5, "orderable": 5, "avg_price": 1, "price": 1, "exchange": "NASD"}},
                       0.0, {t: 12.0, "ZZZZ": 1.0}, {"budget_usd": 1000, "limit_buffer": 0.005})
    assert [(o["side"], o["ticker"], o["qty"]) for o in plan["orders"]] == [("SELL", t, 7)]
    assert plan["ignored_holdings"] == ["ZZZZ"]


def test_run_sends_once_and_records(home):
    s = config.load(home)
    tickers = s.tickers[:3]
    _signal(s, tickers)
    fake = FakeKis({t: 40.0 + i for i, t in enumerate(tickers)}, {tickers[0]: "NYSE"})
    s.cfg.setdefault("broker", {})["budget_usd"] = 5000  # room for every name (config.toml has a $100 live budget)
    out = run_broker(s, now=OPEN_NOW, client=_client(fake))
    assert out["status"] == "sent" and out["accepted"] == len(fake.orders) > 0
    rec = json.loads((s.paths.outputs / "broker" / "2024-12-23.json").read_text(encoding="utf-8"))
    assert rec["sent"] and {r["exchange"] for r in rec["results"] if r["ticker"] == tickers[0]} == {"NYSE"}
    assert "APPKEY" not in json.dumps(rec) and "tok" not in json.dumps(rec["results"])
    assert run_broker(s, now=OPEN_NOW, client=_client(fake))["status"] == "already sent"


def test_caps_closed_market_and_stale_signal_send_nothing(home):
    s = config.load(home)
    tickers = s.tickers[:3]
    _signal(s, tickers)
    fake = FakeKis({t: 40.0 for t in tickers}, {})
    s.cfg.setdefault("broker", {})["max_order_frac"] = 0.0001
    assert run_broker(s, now=OPEN_NOW, client=_client(fake))["status"] == "aborted"
    assert fake.orders == []
    assert run_broker(s, now=datetime(2024, 12, 23, 22, 0, tzinfo=UTC), client=_client(fake))["status"] == "market closed"
    _signal(s, tickers, day="2024-12-20")
    assert run_broker(s, now=OPEN_NOW, client=_client(fake))["status"] == "stale signal"


def test_a_signal_made_after_the_open_is_traded_today_not_next_session(home):
    s = config.load(home)
    tickers = s.tickers[:2]
    s.cfg.setdefault("broker", {})["budget_usd"] = 5000
    fake = FakeKis({t: 40.0 for t in tickers}, {})
    sig = _signal(s, tickers, day="2024-12-24")  # GitHub started the daily job at 10:10 New York time on Monday
    sig.update(generated_at="2024-12-23T15:10:00+00:00", defense={"as_of": "2024-12-20"})
    (s.paths.signals / "latest.json").write_text(json.dumps(sig), encoding="utf-8")
    out = run_broker(s, now=OPEN_NOW, client=_client(fake))
    assert out["status"] == "sent" and fake.orders
    rec = json.loads((s.paths.outputs / "broker" / "2024-12-23.json").read_text(encoding="utf-8"))
    assert rec["decision_date"] == "2024-12-23" and rec["signal_date"] == "2024-12-24" and rec["note"]
    assert not (s.paths.outputs / "broker" / "2024-12-24.json").exists()  # Tuesday's own run is not blocked

    for made, as_of in (("2024-12-23T13:00:00+00:00", "2024-12-20"),   # before the open: a normal next-day signal
                        ("2024-12-20T16:00:00+00:00", "2024-12-19"),   # made on an earlier day
                        ("2024-12-23T15:10:00+00:00", "2024-12-23")):  # used today's (partial) prices
        sig.update(generated_at=made, defense={"as_of": as_of})
        assert not broker.late_signal_for_today(sig, OPEN_NOW)


def test_a_retry_never_orders_a_name_the_brokerage_already_has_today(home):
    s = config.load(home)
    tickers = s.tickers[:2]
    s.cfg.setdefault("broker", {})["budget_usd"] = 5000
    _signal(s, tickers)
    fake = FakeKis({t: 40.0 for t in tickers}, {})
    fake.placed = [tickers[0]]  # an overlapping run sent it, but its record was not committed yet
    out = run_broker(s, now=OPEN_NOW, client=_client(fake))
    assert out["status"] == "already sent" and out["tickers"] == [tickers[0]] and fake.orders == []
    assert run_broker(s, now=OPEN_NOW, client=_client(fake), force=True)["status"] == "sent"


def test_backup_daily_runs_skip_when_the_next_signal_exists(home):
    from stockai import cli
    from stockai.signals import signal_ready

    s = config.load(home)
    monday_night = datetime(2024, 12, 24, 4, 17, tzinfo=UTC)  # 23:17 New York time on Monday
    assert signal_ready(s, monday_night) is None
    _signal(s, s.tickers[:1], day="2024-12-24")
    assert signal_ready(s, monday_night) == "2024-12-24"
    assert signal_ready(s, datetime(2024, 12, 24, 15, 0, tzinfo=UTC)) is None  # after Tuesday's open: Wednesday next

    class Args:
        phase, if_needed = "all", True

    import stockai.signals as signals

    real = signals.signal_ready
    signals.signal_ready = lambda settings: "2024-12-24"
    try:
        assert cli.cmd_daily(Args(), s) == 0  # returns before collecting anything
    finally:
        signals.signal_ready = real


def test_without_keys_only_plans_and_live_needs_consent(home, monkeypatch):
    s = config.load(home)
    for k in ("KIS_APP_KEY", "KIS_APP_SECRET", "KIS_ACCOUNT", "KIS_ALLOW_LIVE"):
        monkeypatch.delenv(k, raising=False)
    _signal(s, s.tickers[:3])
    assert run_broker(s, now=OPEN_NOW)["status"] == "dry run"
    monkeypatch.setenv("KIS_APP_KEY", "k")
    monkeypatch.setenv("KIS_APP_SECRET", "x")
    monkeypatch.setenv("KIS_ACCOUNT", "50123456-01")
    with pytest.raises(KisError):
        client_from_env({"mode": "live", "min_interval_live": 0.1})
    assert client_from_env({"mode": "mock", "min_interval_mock": 0.1}).mode == "mock"


def test_small_account_uses_proxy_and_fills_one_share(home):
    from stockai.broker import apply_proxies

    w, used = apply_proxies({"RSP": 1.0}, 100.0, {"RSP": 212.0, "SPYM": 84.0}, {"RSP": "SPYM"})
    assert w == {"SPYM": 1.0} and used == {"RSP": "SPYM"}
    w, used = apply_proxies({"RSP": 1.0}, 1000.0, {"RSP": 212.0, "SPYM": 84.0}, {"RSP": "SPYM"})
    assert w == {"RSP": 1.0} and not used  # the original fits: no stand-in

    s = config.load(home)
    tickers = s.tickers[:4]
    sig = _signal(s, tickers)
    prices = {tickers[0]: 30.0, tickers[1]: 45.0, tickers[2]: 80.0, tickers[3]: 95.0}
    params = strategy.Params.from_cfg(s.cfg)
    bc = {"budget_usd": 100, "limit_buffer": 0.005, "drift_band": 0.2, "fill_whole_shares": True}
    plan = plan_orders(s, sig, strategy.Book(cash=params.capital), {}, 100.0, prices, bc)
    assert all(o["qty"] == 1 and o["side"] == "BUY" for o in plan["orders"])
    assert sum(o["value"] for o in plan["orders"]) <= 100
    assert len(plan["orders"]) >= 1 and plan["filled_one_share"]
    # next day: the bought share is kept, not sold and bought again
    held = {o["ticker"]: {"qty": 1, "orderable": 1, "avg_price": o["ref_price"], "price": o["ref_price"],
                          "exchange": "NASD"} for o in plan["orders"]}
    cash = 100.0 - sum(o["value"] for o in plan["orders"])
    again = plan_orders(s, sig, strategy.Book(cash=params.capital), held, cash, prices, bc)
    assert not [o for o in again["orders"] if o["side"] == "SELL"]


def test_journal_lists_orders(home):
    from stockai.broker import write_journal

    s = config.load(home)
    tickers = s.tickers[:3]
    _signal(s, tickers)
    run_broker(s, dry_run=True, now=OPEN_NOW)
    text = write_journal(s).read_text(encoding="utf-8")
    assert "매매일지" in text and "계획만" in text and "매수" in text


def test_daily_checks_fills_and_plans_with_one_token(home, monkeypatch):
    import argparse

    import stockai.broker as broker
    from stockai import cli

    s = config.load(home)
    tickers = s.tickers[:2]
    _signal(s, tickers)
    run_broker(s, dry_run=True, now=OPEN_NOW)  # an earlier order day, so the fill check really calls the API
    fake = FakeKis({t: 40.0 for t in tickers}, {})
    monkeypatch.setattr(broker, "client_from_env", lambda bc: _client(fake, mode="live"))
    args = argparse.Namespace(action="daily", dry_run=True, force=False, date=None)
    assert cli.cmd_broker(args, s) == 0
    paths = [c[1] for c in fake.calls]
    assert paths.count("/oauth2/tokenP") == 1 and any(p.endswith("/inquire-ccnl") for p in paths)


def test_account_view_matches_orders_to_fills(home):
    """The app's 내 계좌 view: each planned order gets its outcome (filled, rejected, plan only) and holdings show P&L."""
    s = config.load(home)
    d = s.paths.outputs / "broker"
    d.mkdir(parents=True, exist_ok=True)
    o1 = {"side": "BUY", "ticker": "AAA", "name": "에이", "qty": 2, "ref_price": 10.0, "limit": 10.1, "value": 20.2}
    o2 = {"side": "BUY", "ticker": "BBB", "name": "비", "qty": 1, "ref_price": 50.0, "limit": 50.5, "value": 50.5}
    plan = {"orders": [o1, o2], "substituted": {}}
    (d / "2024-12-20.json").write_text(json.dumps({
        "decision_date": "2024-12-20", "run_at": "2024-12-20T15:05:00+00:00", "mode": "live", "status": "sent", "sent": True,
        "exposure": 1.0, "account": {"holdings": {}, "buying_power_usd": 100.0}, "plan": plan,
        "results": [{**o1, "ok": True, "odno": "1"}, {**o2, "ok": False, "error": "잔고 부족"}]}), encoding="utf-8")
    (d / "2024-12-20.fills.json").write_text(json.dumps({
        "decision_date": "2024-12-20", "checked_at": "2024-12-23T15:05:00+00:00",
        "orders": [{"odno": "1", "symbol": "AAA", "side": "BUY", "qty": 2, "filled_qty": 2, "filled_price": 10.0}],
        "holdings": {"AAA": {"qty": 2, "avg_price": 10.0, "price": 11.0}}}), encoding="utf-8")
    (d / "2024-12-23.json").write_text(json.dumps({
        "decision_date": "2024-12-23", "run_at": "2024-12-23T15:05:10+00:00", "mode": "live", "status": "dry run", "sent": False,
        "exposure": 0.0, "plan": {"orders": [{**o1, "side": "SELL"}]}, "results": []}), encoding="utf-8")
    v = broker.account_view(s)
    assert [o["status"] for o in v["orders"]] == ["계획만", "체결", "거부"]
    assert v["orders"][1]["filled_price"] == 10.0 and v["orders"][2]["reason"] == "잔고 부족"
    h = v["holdings"][0]
    assert h["ticker"] == "AAA" and h["pnl"] == 2.0 and abs(h["pnl_pct"] - 0.1) < 1e-9
    assert v["connected"] and v["total"] == 122.0 and v["days"][0]["date"] == "2024-12-23"
