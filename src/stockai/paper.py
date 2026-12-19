"""Paper trading account (outputs/paper): book.json, trades.csv, equity.csv, dividends.csv, summary.{json,md}.

The account runs the live algorithm as a real account would: each weekday's signal (made before the US open)
is filled at that session's actual open once its bar exists, with commission, slippage and the minimum order
size, then marked to the close. Prices are as traded, not back-adjusted: dividends arrive as cash on the
ex-date net of withholding tax, and splits multiply the share count. The won/dollar conversion spread is
charged when the capital is converted (and again on the won value), or on every trade for won orders. A SPY
buy-and-hold account with the same start, capital and costs runs alongside as the benchmark, and every day is
also valued in won.

``replay`` writes a separate preview (outputs/paper/preview) of the same algorithm over recent sessions. It
never touches the live account. ``reset_account`` archives the ledger and opens a fresh account.
"""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import defense, rules, strategy
from .config import Settings
from .features import build_dataset, read_stock
from .store import Store

TRADE_FIELDS = ["date", "ticker", "name", "side", "shares", "price", "cost", "pnl", "return", "held_days", "mode"]
EQUITY_FIELDS = ["date", "equity", "cash", "positions", "exposure", "mode", "bench", "usdkrw", "equity_krw"]
DIV_FIELDS = ["date", "ticker", "name", "shares", "per_share", "amount", "mode"]
LEDGER = ("book.json", "trades.csv", "equity.csv", "dividends.csv", "summary.json", "summary.md", "replay_scores.csv")
BENCH = "SPY"
GAINS_TAX_RATE = 0.22             # Korean tax on overseas stock gains ...
GAINS_TAX_EXEMPT_KRW = 2_500_000  # ... above this much realised gain per calendar year


# ── Ledger files ─────────────────────────────────────────────────────────────
def new_account(params: strategy.Params, capital: float | None = None) -> tuple[strategy.Book, dict]:
    """A fresh book and its metadata: ``capital`` dollars' worth of won, converted at the account's fx terms."""
    capital = float(capital or params.capital)
    p = strategy.Params(**{**params.__dict__, "capital": capital})
    meta = {"capital": capital, "opened_at": datetime.now(UTC).date().isoformat(), "started_at": None,
            "bench": None, "fx_fee": params.fx_fee, "fx_mode": params.fx_mode,
            "fx_cost_open": round(capital - p.opening_cash, 4)}
    return strategy.Book(cash=p.opening_cash), meta



def _root(settings: Settings, preview: bool = False) -> Path:
    root = settings.paths.paper / "preview" if preview else settings.paths.paper
    root.mkdir(parents=True, exist_ok=True)
    return root


def _read_meta(root: Path) -> dict:
    path = root / "book.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_book(settings: Settings, root: Path | None = None) -> strategy.Book:
    data = _read_meta(root or _root(settings))
    if not data:
        return strategy.Book(cash=strategy.Params.from_cfg(settings.cfg).capital)
    book = strategy.Book(cash=float(data["cash"]))
    fields = set(strategy.Position.__dataclass_fields__)
    for p in data.get("positions", []):
        book.positions[p["ticker"]] = strategy.Position(**{k: v for k, v in p.items() if k in fields})
    return book


def save_book(settings: Settings, book: strategy.Book, last_date: str | None, prices: dict[str, float],
              root: Path | None = None, meta: dict | None = None) -> None:
    root = root or _root(settings)
    meta = meta if meta is not None else _read_meta(root)
    data = {
        "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "capital": meta.get("capital", strategy.Params.from_cfg(settings.cfg).capital),
        "started_at": meta.get("started_at"), "opened_at": meta.get("opened_at"),
        "last_processed_date": last_date,
        "cash": round(book.cash, 4),
        "equity": round(book.equity(prices), 2),
        "bench": meta.get("bench"),
        "fx_fee": meta.get("fx_fee", 0.0), "fx_mode": meta.get("fx_mode", "once"),
        "fx_cost_open": meta.get("fx_cost_open", 0.0),
        "positions": [
            {**asdict(p), "name": settings.stock_name(p.ticker), "last_price": prices.get(p.ticker)}
            for p in book.positions.values()
        ],
    }
    (root / "book.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def _append(path: Path, fields: list[str], rows: list[dict]) -> None:
    if not rows:
        return
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            header = fh.readline().strip().split(",")
        if header != fields:  # older ledger layout: rewrite it with the current columns
            old = pd.read_csv(path)
            pd.concat([old, pd.DataFrame(rows)], ignore_index=True).reindex(columns=fields).to_csv(path, index=False)
            return
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


# ── Prices as traded ─────────────────────────────────────────────────────────
@dataclass
class TradePrices:
    opens: pd.DataFrame
    closes: pd.DataFrame        # forward-filled so a halted stock keeps its last close
    div: pd.DataFrame           # after-tax dividend per share on the ex-date
    splits: pd.DataFrame        # new shares per old share on the ex-date (NaN otherwise)
    usdkrw: pd.Series


def trade_prices(store: Store, tickers: list[str]) -> TradePrices:
    opens, closes, div, splits = {}, {}, {}, {}
    for t in dict.fromkeys(tickers):
        df = read_stock(store, t)
        if df.empty:
            continue
        opens[t] = df["open"].where(df["open"] > 0, df["close"].shift(1))
        closes[t] = df["close"]
        div[t] = df["net_dividend"] if "net_dividend" in df else pd.Series(0.0, index=df.index)
        splits[t] = store.read_splits(t)
    frame = lambda d: pd.DataFrame(d).sort_index()  # noqa: E731
    fx = store.read_ohlcv("USDKRW")
    return TradePrices(frame(opens), frame(closes).ffill(limit=10), frame(div).fillna(0.0), frame(splits),
                       fx["close"] if not fx.empty else pd.Series(dtype=float))


def won_value(book: strategy.Book, equity: float, fx: float, params: strategy.Params) -> float:
    """Won received if the account were sold and converted back today (conversion spread deducted)."""
    if params.fx_mode == "per_trade":  # cash is already won; holdings pay the spread when sold
        return (book.cash + (equity - book.cash) * (1 - params.fx_fee)) * fx
    return equity * fx * (1 - params.fx_fee)


def _fx_on(fx: pd.Series, ts: pd.Timestamp) -> float | None:
    if fx.empty:
        return None
    v = fx.asof(ts)
    return None if pd.isna(v) else float(v)


def _row(frame: pd.DataFrame, ts: pd.Timestamp) -> dict[str, float]:
    if ts not in frame.index:
        return {}
    return {t: float(v) for t, v in frame.loc[ts].items() if pd.notna(v) and v != 0}


# ── One session ──────────────────────────────────────────────────────────────
def settle_day(settings: Settings, book: strategy.Book, meta: dict, ts: pd.Timestamp, px: TradePrices,
               scores: dict[str, float], params: strategy.Params, exposure: float, mode: str,
               apply_splits: bool = False):
    """Apply one session to the account: corporate actions at the open, then the signal's orders at the open,
    then mark to the close. Returns (trades, dividends, equity row).

    Stored prices are on one split-adjusted basis (collect refetches the whole history after a split), so a
    replay over stored history must NOT also multiply share counts on split dates. Only the live account,
    whose shares were bought on the basis in force at the time and kept on disk, converts them on the ex-date
    (``apply_splits=True``)."""
    day = str(ts.date())
    opens, closes = _row(px.opens, ts), _row(px.closes, ts)
    splits, divs = _row(px.splits, ts), _row(px.div, ts)
    for t, pos in book.positions.items():
        if apply_splits and (r := splits.get(t)) and r > 0 and r != 1:
            pos.shares, pos.entry_price = pos.shares * r, pos.entry_price / r
    paid = []
    for t, pos in book.positions.items():  # shares held overnight into the ex-date earn the dividend
        if (d := divs.get(t)) and d > 0:
            book.cash += pos.shares * d
            paid.append({"date": day, "ticker": t, "name": settings.stock_name(t), "shares": round(pos.shares, 4),
                         "per_share": round(d, 4), "amount": round(pos.shares * d, 4), "mode": mode})
    bench = meta.get("bench")
    if bench is None and BENCH in opens:
        fill = opens[BENCH] * (1 + params.slip)
        start_cash = float(meta["capital"]) - float(meta.get("fx_cost_open", 0.0))
        shares = start_cash / (fill * (1 + params.fee))
        bench = meta["bench"] = {"ticker": BENCH, "shares": shares, "cash": 0.0, "start": day,
                                 "start_price": round(fill, 4)}
    elif bench is not None:
        if apply_splits and (r := splits.get(BENCH)) and r > 0 and r != 1:
            bench["shares"] *= r
        bench["cash"] += bench["shares"] * divs.get(BENCH, 0.0)

    live = {t: s for t, s in scores.items() if t in opens}
    params = params.for_universe(len(live))
    sells, buys = strategy.decide(live, book, params, exposure)
    trades = strategy.execute(book, sells, buys, opens, params, day, exposure)
    strategy.end_of_day(book)
    for t in trades:
        t["name"] = settings.stock_name(t["ticker"])
        t["mode"] = mode
    fx = _fx_on(px.usdkrw, ts)
    equity = book.equity(closes)
    eq = {"date": day, "equity": round(equity, 2), "cash": round(book.cash, 2), "positions": len(book.positions),
          "exposure": exposure, "mode": mode,
          "bench": round(bench["shares"] * closes.get(BENCH, 0.0) + bench["cash"], 2) if bench else None,
          "usdkrw": round(fx, 2) if fx else None, "equity_krw": round(won_value(book, equity, fx, params)) if fx else None}
    return trades, paid, eq


# ── Live account ─────────────────────────────────────────────────────────────
def run_paper(settings: Settings) -> dict:
    """Fill every pending signal whose session bar now exists."""
    store = Store(settings.paths.db)
    params = strategy.Params.from_cfg(settings.cfg)
    px = trade_prices(store, settings.tradeables + [BENCH])
    if px.opens.empty:
        return {"status": "no price data"}
    root = _root(settings)
    meta = _read_meta(root)
    if meta:
        book = load_book(settings, root)
        meta.setdefault("capital", params.capital)
    else:
        book, meta = new_account(params)
    last_bar = px.opens.index.max()
    done = meta.get("last_processed_date")
    processed, n_trades = [], 0
    for path in sorted(settings.paths.signals.glob("20*.json")):
        sig = json.loads(path.read_text(encoding="utf-8"))
        day = sig["decision_date"]
        ts = pd.Timestamp(day)
        if (done and day <= done) or ts > last_bar:
            continue
        if ts not in px.opens.index:  # holiday: nothing traded that day
            done = day
            continue
        scores = {r["ticker"]: r["score"] for r in sig["ranking"]}
        trades, paid, eq = settle_day(settings, book, meta, ts, px, scores, params, float(sig.get("exposure", 1.0)),
                                      "live", apply_splits=True)
        meta["started_at"] = meta.get("started_at") or day
        _append(root / "trades.csv", TRADE_FIELDS, trades)
        _append(root / "dividends.csv", DIV_FIELDS, paid)
        _append(root / "equity.csv", EQUITY_FIELDS, [eq])
        n_trades += len(trades)
        processed.append(day)
        done = day
    save_book(settings, book, done, _row(px.closes, last_bar), root, meta)
    summary = write_summary(settings, root)
    return {"processed_days": processed, "trades": n_trades, "cash": round(book.cash, 2),
            "positions": sorted(book.positions), "equity": summary.get("equity"), "return": summary.get("return")}


def reset_account(settings: Settings, capital: float | None = None, after: str | None = None) -> dict:
    """Archive the current ledger and open a fresh account that starts with the next signal."""
    root = _root(settings)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    archived = []
    for name in LEDGER:
        if (root / name).exists():
            dest = root / "archive" / stamp
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(str(root / name), str(dest / name))
            archived.append(name)
    params = strategy.Params.from_cfg(settings.cfg)
    book, meta = new_account(params, capital)
    store = Store(settings.paths.db)
    last = after or store.last_date(settings.benchmark) or store.last_date(BENCH)
    save_book(settings, book, last, {}, root, meta)
    write_summary(settings, root)
    return {"capital": meta["capital"], "cash_after_conversion": round(book.cash, 2),
            "fx_cost_open": meta["fx_cost_open"], "first_session_after": last,
            "archived": f"archive/{stamp}" if archived else None}


# ── Summary ──────────────────────────────────────────────────────────────────
def account_summary(settings: Settings, root: Path | None = None) -> dict:
    root = root or _root(settings)
    meta = _read_meta(root)
    if not meta:
        return {}
    capital = float(meta.get("capital") or 0)
    eq = pd.read_csv(root / "equity.csv") if (root / "equity.csv").exists() else pd.DataFrame()
    tr = pd.read_csv(root / "trades.csv") if (root / "trades.csv").exists() else pd.DataFrame()
    dv = pd.read_csv(root / "dividends.csv") if (root / "dividends.csv").exists() else pd.DataFrame()
    out = {"capital": capital, "opened_at": meta.get("opened_at"), "started_at": meta.get("started_at"),
           "last_date": meta.get("last_processed_date"), "equity": float(meta.get("equity") or capital),
           "cash": float(meta.get("cash") or 0), "positions": len(meta.get("positions", [])), "days": len(eq)}
    out["return"] = out["equity"] / capital - 1 if capital else None
    if len(eq):
        last = eq.iloc[-1]
        if pd.notna(last.get("bench")):
            out["bench_equity"] = float(last["bench"])
            out["bench_return"] = float(last["bench"]) / capital - 1
            out["excess_return"] = out["return"] - out["bench_return"]
        if pd.notna(last.get("equity_krw")) and pd.notna(eq.iloc[0].get("usdkrw")):
            out["equity_krw"] = float(last["equity_krw"])
            out["capital_krw"] = capital * float(eq.iloc[0]["usdkrw"])
            out["return_krw"] = out["equity_krw"] / out["capital_krw"] - 1
        curve = eq.set_index("date")["equity"]
        out["max_drawdown"] = float((curve / curve.cummax() - 1).min())
    out["fx_fee"], out["fx_mode"] = float(meta.get("fx_fee") or 0.0), meta.get("fx_mode", "once")
    out["fx_cost_open"] = float(meta.get("fx_cost_open") or 0.0)
    out["fees"] = float(tr["cost"].sum()) if len(tr) else 0.0
    out["trades"] = len(tr)
    out["dividends"] = float(dv["amount"].sum()) if len(dv) else 0.0
    sells = tr[tr["side"] == "SELL"] if len(tr) else tr
    out["sells"] = len(sells)
    out["realized_pnl"] = float(sells["pnl"].sum()) if len(sells) else 0.0
    out["win_rate"] = float((sells["pnl"] > 0).mean()) if len(sells) else None
    # Korean tax on overseas stock gains this calendar year (estimate: each sale converted at that day's rate)
    year = str(datetime.now(UTC).year)
    fx = eq.set_index("date")["usdkrw"].dropna() if len(eq) and "usdkrw" in eq else pd.Series(dtype=float)
    gains_krw = 0.0
    if len(sells) and len(fx):
        for r in sells[sells["date"].astype(str).str.startswith(year)].itertuples():
            gains_krw += r.pnl * float(fx.get(r.date, fx.iloc[-1]))
    out["realized_krw_this_year"] = round(gains_krw)
    out["est_gains_tax_krw"] = round(max(0.0, gains_krw - GAINS_TAX_EXEMPT_KRW) * GAINS_TAX_RATE)
    return out


def _money(v) -> str:
    return "-" if v is None else f"${v:,.2f}"


def _pct(v) -> str:
    return "-" if v is None else f"{v:+.2%}"


def write_summary(settings: Settings, root: Path) -> dict:
    s = account_summary(settings, root)
    (root / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    preview = root.name == "preview"
    krw = f"₩{round(s['equity_krw']):,}" if s.get("equity_krw") else "-"
    win = "-" if s.get("win_rate") is None else f"{s['win_rate']:.0%}"
    lines = [f"# 모의매매 {'재현(미리보기)' if preview else '계좌'} 요약", "",
             f"- 시작 금액 {_money(s.get('capital'))} · 첫 거래일 {s.get('started_at') or '다음 신호부터'} · "
             f"마지막 정산 {s.get('last_date')}",
             f"- 평가금액 **{_money(s.get('equity'))}** ({_pct(s.get('return'))}) · 현금 {_money(s.get('cash'))} · "
             f"보유 {s.get('positions')}개",
             f"- 같은 날 같은 금액으로 SPY만 샀다면 {_money(s.get('bench_equity'))} ({_pct(s.get('bench_return'))})"
             f" → 초과수익 {_pct(s.get('excess_return'))}",
             f"- 원화 환산 {krw} (환율 포함 {_pct(s.get('return_krw'))}) · 최대낙폭 {_pct(s.get('max_drawdown'))}",
             f"- 환전 수수료 {s.get('fx_fee', 0):.2%} ({'원화주문: 매매마다' if s.get('fx_mode') == 'per_trade' else '입금·환급 때 한 번씩'})"
             f" · 입금 환전 비용 {_money(s.get('fx_cost_open'))} · 원화 평가는 되찾을 때 환전 비용을 뺀 금액",
             f"- 수수료·슬리피지 {_money(s.get('fees'))} · 세후 배당 수령 {_money(s.get('dividends'))} · "
             f"실현손익 {_money(s.get('realized_pnl'))} · 매도 {s.get('sells', 0)}건 승률 {win}",
             f"- 올해 실현이익(원화) ₩{s.get('realized_krw_this_year', 0):,} → 양도세 추정 "
             f"₩{s.get('est_gains_tax_krw', 0):,} (연 250만원 공제 후 22%)", "",
             "> 실제 계좌처럼 개장 시가에 체결하고 수수료·슬리피지·환전 수수료·최소 주문금액·배당 원천징수 15%·"
             "주식분할을 반영합니다. 증권사별 소수점 체결 방식(정해진 시각 일괄 체결 등)은 반영하지 않았습니다.", ""]
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return s


# ── Replay preview ───────────────────────────────────────────────────────────
def _exposure_history(settings: Settings) -> pd.Series:
    """Exposure the news adjustment set on each day it ran (empty before the first adjustment)."""
    vals = {}
    for p in sorted((settings.paths.outputs / "coefficients" / "history").glob("*.json")):
        try:
            vals[pd.Timestamp(p.stem)] = float(json.loads(p.read_text(encoding="utf-8"))["exposure"])
        except (KeyError, ValueError):
            continue
    return pd.Series(vals, dtype=float).sort_index()


def _model_scores(settings: Settings, window: pd.DatetimeIndex) -> tuple[pd.DataFrame, str]:
    """Out-of-sample model scores over ``window``: trained only on data before it (purged by the horizon)."""
    from .model import _model_cfg, fit_model, prepare, sector_map, target_horizon

    mc = _model_cfg(settings)
    ds = build_dataset(settings)
    full, cols, target = prepare(ds, mc, sector_map(settings))
    h = target_horizon(target)
    dates = np.array(sorted(full["date"].unique()))
    purge_end = dates[np.searchsorted(dates, np.datetime64(window[0])) - h]
    train = full[(full["date"] >= pd.Timestamp(mc["train_start"])) & (full["date"] < purge_end) & full["_y"].notna()]
    model = fit_model(mc, train, cols, target, train["_y"], np.ones(len(train), dtype=bool))
    test = full[full["date"].isin(window)].copy()
    test["score"] = model.predict(test[cols])
    return test.pivot_table(index="date", columns="ticker", values="score"), str(pd.Timestamp(purge_end).date())


def replay(settings: Settings, days: int = 63) -> dict:
    """The live algorithm over the last ``days`` sessions with a fresh account, written to outputs/paper/preview.
    Out of sample: the model (if any) is trained only on data before the window; rules and equal weight need
    no training. Past news exposure is used where it was recorded, 1.0 before that."""
    from .model import member_frame, performance

    store = Store(settings.paths.db)
    params = strategy.Params.from_cfg(settings.cfg)
    px = trade_prices(store, settings.tradeables + [BENCH])
    window = px.opens.index[-days:]
    kind, rule = settings.cfg.get("_champion_kind"), settings.cfg.get("_champion_rule")
    train_end = None
    if rule:
        tickers = rules.universe(settings, rule["universe"])
        scores = rules.member_scores(rules.rule_scores(rule, rules.price_panel(store, tickers), tickers, window),
                                     settings.membership)
    elif kind == "equal_weight":
        stocks = [t for t in settings.history_tickers if t in px.opens.columns]
        held = px.opens.loc[window, stocks].notna() & member_frame(settings, window, stocks)
        scores = held.astype(float).where(lambda x: x > 0) * 0.0
    else:
        scores, train_end = _model_scores(settings, window)
    root = _root(settings, preview=True)
    for name in LEDGER:
        (root / name).unlink(missing_ok=True)
    book, meta = new_account(params)
    expo = _exposure_history(settings)
    dc = defense.defense_cfg(settings)
    guard = (defense.session_multipliers(defense.benchmark_close(store, dc), window, dc) if dc["enabled"]
             else pd.Series(1.0, index=window))
    trades_all, divs_all, eq_rows = [], [], []
    for ts in window:
        row = scores.loc[ts] if ts in scores.index else pd.Series(dtype=float)
        sc = {t: float(v) for t, v in row.items() if pd.notna(v)}
        e = (float(expo.asof(ts)) if len(expo) and ts >= expo.index[0] else 1.0) * float(guard[ts])
        trades, paid, eq = settle_day(settings, book, meta, ts, px, sc, params, e, "replay")
        meta["started_at"] = meta.get("started_at") or str(ts.date())
        trades_all += trades
        divs_all += paid
        eq_rows.append(eq)
    _append(root / "trades.csv", TRADE_FIELDS, trades_all)
    _append(root / "dividends.csv", DIV_FIELDS, divs_all)
    _append(root / "equity.csv", EQUITY_FIELDS, eq_rows)
    save_book(settings, book, str(window[-1].date()), _row(px.closes, window[-1]), root, meta)
    summary = write_summary(settings, root)
    eq = pd.DataFrame(eq_rows).set_index("date")["equity"]
    return {"window": [str(window[0].date()), str(window[-1].date())], "train_end": train_end,
            "champion": settings.cfg.get("_champion_id"), "trades": len(trades_all), "performance": performance(eq),
            "summary": {k: summary.get(k) for k in ("equity", "return", "bench_return", "excess_return",
                                                     "dividends", "fees")}}
