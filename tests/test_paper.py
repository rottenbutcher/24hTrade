import json

import pandas as pd
from conftest import synthetic_ohlcv

from stockai import config, strategy
from stockai.paper import account_summary, replay, reset_account, run_paper
from stockai.store import Store


def _signal(s, day: str, scores: dict) -> None:
    sig = {"decision_date": day, "exposure": 1.0,
           "ranking": [{"ticker": t, "score": v} for t, v in scores.items()]}
    (s.paths.signals / f"{day}.json").write_text(json.dumps(sig), encoding="utf-8")


def test_live_account_fills_dividends_splits_and_benchmark(home):
    s = config.load(home)
    store = Store(s.paths.db)
    store.upsert_ohlcv("SPY", synthetic_ohlcv(pd.bdate_range("2022-01-03", "2024-12-31"), seed=77, start=400.0))
    out = reset_account(s, capital=1000)
    assert out["capital"] == 1000 and out["first_session_after"] == "2024-12-31"
    book = json.loads((s.paths.paper / "book.json").read_text(encoding="utf-8"))
    book["last_processed_date"] = "2024-12-20"  # pretend the account opened a few sessions earlier
    (s.paths.paper / "book.json").write_text(json.dumps(book), encoding="utf-8")
    a, b = s.tickers[0], s.tickers[1]
    for t in s.tickers:
        store.log_fetch(f"actions:{t}", "yahoo")
    store.upsert_actions(a, pd.DataFrame({"dividends": [1.0], "stock_splits": [0.0]}, index=[pd.Timestamp("2024-12-24")]))
    store.upsert_actions(b, pd.DataFrame({"dividends": [0.0], "stock_splits": [2.0]}, index=[pd.Timestamp("2024-12-24")]))
    _signal(s, "2024-12-23", {t: 0.01 for t in s.tickers})
    _signal(s, "2024-12-24", {t: 0.01 for t in s.tickers})
    res = run_paper(s)
    assert res["processed_days"] == ["2024-12-23", "2024-12-24"]
    trades = pd.read_csv(s.paths.paper / "trades.csv")
    bought = trades[trades["side"] == "BUY"].set_index("ticker")["shares"]
    book = json.loads((s.paths.paper / "book.json").read_text(encoding="utf-8"))
    held = {p["ticker"]: p["shares"] for p in book["positions"]}
    assert abs(held[b] - 2 * bought[b]) < 1e-3  # split doubled the share count
    div = pd.read_csv(s.paths.paper / "dividends.csv")
    assert list(div["ticker"]) == [a]
    assert abs(div["amount"].iloc[0] - bought[a] * 1.0 * (1 - Store.dividend_tax)) < 1e-3
    eq = pd.read_csv(s.paths.paper / "equity.csv")
    assert eq["bench"].notna().all() and eq["usdkrw"].notna().all() and (eq["mode"] == "live").all()
    summ = account_summary(s)
    assert summ["capital"] == 1000 and "bench_return" in summ and summ["dividends"] > 0
    assert (s.paths.paper / "summary.md").read_text(encoding="utf-8").startswith("# 모의매매 계좌 요약")
    assert run_paper(s)["processed_days"] == []  # nothing is filled twice


def test_replay_preview_leaves_live_ledger_alone(home):
    s = config.load(home)
    reset_account(s, capital=1000)
    before = (s.paths.paper / "book.json").read_text(encoding="utf-8")
    out = replay(s, days=20)
    assert out["trades"] > 0 and (s.paths.paper / "preview" / "equity.csv").exists()
    assert (s.paths.paper / "book.json").read_text(encoding="utf-8") == before


def test_minimum_order_value():
    p = strategy.Params(capital=100, max_positions=50, fractional=True, min_order_value=5.0, entry_threshold=-1)
    book = strategy.Book(cash=100)
    sells, buys = strategy.decide({"A": 0.1, "B": 0.2}, book, p)
    trades = strategy.execute(book, sells, buys, {"A": 10.0, "B": 10.0}, p, "2024-01-02")
    assert trades == []  # 100 / 50 slots ≈ $2 per position, below the $5 minimum
