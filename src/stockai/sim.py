"""빠른 모의매매: 금액·기간·전략을 골라 과거 시세로 계좌 가치가 어떻게 변했을지 몇 초 안에 계산합니다.

The same daily accounting as the paper account (``paper.settle_day``: commission, slippage, the won/dollar
spread, after-tax dividends, splits, and SPY bought with the same money for comparison) over a chosen window.
Only rule strategies run here (holding an ETF, ETF momentum, the champion when it is a rule or equal weight),
because they need no model training: the desktop app runs this without scikit-learn, in seconds.

The 하락장 방어 switch applies the same 200-day-trend defense the live account uses, and the news-based
exposure where it was recorded. Past results are not a promise of future returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import defense, rules, strategy
from .config import Settings
from .paper import BENCH, _exposure_history, new_account, settle_day, trade_prices
from .store import Store

NO = -1e9
HOLD = {"max_positions": 1, "entry_threshold": NO, "exit_threshold": NO, "max_hold_days": 1_000_000_000,
        "rank_exit": 0, "rebalance_band": 0.5, "fractional": True}
FIXED = {
    "spy": ("S&P 500 보유 (SPY)", {"rule": "hold", "universe": ["SPY"]}, HOLD),
    "rsp": ("S&P 500 동일가중 보유 (RSP)", {"rule": "hold", "universe": ["RSP"]}, HOLD),
    "qqq": ("나스닥100 보유 (QQQ)", {"rule": "hold", "universe": ["QQQ"]}, HOLD),
    "etf_momentum": ("ETF 12개월 모멘텀 1위 · 하락 시 현금",
                     {"rule": "momentum", "lookback": 252, "universe": "etf"},
                     {**rules.rule_portfolios({"rule": "momentum", "universe": "etf"})[0], "fractional": True}),
}
MAX_TICKERS = 60  # keeps a run to seconds; the 500-stock rules belong to the weekly research job


def _champion(settings: Settings) -> tuple[str, dict | None]:
    rule = settings.cfg.get("_champion_rule")
    if settings.cfg.get("_champion_kind") == "equal_weight" and rule:
        return f"현재 챔피언 · 균등보유 ({', '.join(rule['universe'])})", rule
    if rule and len(rules.universe(settings, rule["universe"])) <= MAX_TICKERS:
        return "현재 챔피언 · " + rules.describe_rule(rule, settings.cfg.get("strategy", {})), rule
    return "현재 챔피언 (모델 또는 500종목 규칙: 빠른 모의매매로는 계산하지 않습니다)", None


def options(settings: Settings) -> dict:
    """Choices for the app's form: strategies, the date range with prices, the paper account's amount."""
    label, rule = _champion(settings)
    first = last = None
    with Store(settings.paths.db).connect() as con:
        first, last = con.execute("SELECT min(date), max(date) FROM ohlcv WHERE ticker=?", (BENCH,)).fetchone()
    return {"strategies": [{"id": "champion", "label": label, "ok": rule is not None},
                           *({"id": k, "label": v[0], "ok": True} for k, v in FIXED.items())],
            "first": first, "last": last, "capital": float(settings.cfg.get("strategy", {}).get("capital", 1000))}


def _setup(settings: Settings, which: str) -> tuple[dict, dict]:
    """(rule, strategy settings) for a strategy id."""
    if which == "champion":
        _, rule = _champion(settings)
        if rule is None:
            raise ValueError("현재 챔피언은 모델 전략이라 빠른 모의매매로 계산할 수 없습니다. 다른 전략을 고르세요.")
        return rule, dict(settings.cfg.get("strategy", {}))
    if which not in FIXED:
        raise ValueError(f"알 수 없는 전략: {which}")
    _, rule, port = FIXED[which]
    base = dict((settings.cfg.get("_base") or {}).get("strategy") or settings.cfg.get("strategy", {}))
    return rule, {**base, **port}


def simulate(settings: Settings, start: str, end: str, capital: float, which: str = "champion",
             use_defense: bool = True) -> dict:
    capital = float(capital)
    if not 10 <= capital <= 100_000_000:
        raise ValueError("금액은 $10 ~ $100,000,000 사이로 입력하세요")
    rule, strat = _setup(settings, which)
    cfg = {"strategy": {**strat, "capital": capital}, "defense": settings.cfg.get("defense", {})}
    params = strategy.Params.from_cfg(cfg)
    if not use_defense:
        params.parking = ""
    store = Store(settings.paths.db)
    tickers = rules.universe(settings, rule["universe"])
    px = trade_prices(store, tickers + [BENCH] + ([params.parking] if params.parking else []))
    if BENCH not in px.opens.columns:
        raise ValueError("SPY 시세가 없습니다. 먼저 데이터 새로고침을 하세요.")
    sessions = px.opens[BENCH].dropna().index
    window = sessions[(sessions >= pd.Timestamp(start)) & (sessions <= pd.Timestamp(end))]
    if len(window) < 2:
        raise ValueError(f"{start} ~ {end}에는 거래일 시세가 2일 이상 없습니다 (저장된 시세 {sessions[0].date()} ~ "
                         f"{sessions[-1].date()})")
    scores = rules.member_scores(rules.rule_scores(rule, rules.price_panel(store, tickers), tickers, window,
                                                   membership=settings.membership), settings.membership)
    dc = defense.defense_cfg(settings)
    guard = (defense.session_multipliers(defense.benchmark_close(store, dc), window, dc)
             if use_defense and dc.get("enabled", True) else pd.Series(1.0, index=window))
    expo = _exposure_history(settings) if use_defense else pd.Series(dtype=float)
    book, meta = new_account(params, capital)
    trades_all, divs, rows = [], [], []
    for ts in window:
        row = scores.loc[ts] if ts in scores.index else pd.Series(dtype=float)
        sc = {t: float(v) for t, v in row.items() if pd.notna(v)}
        e = (float(expo.asof(ts)) if len(expo) and ts >= expo.index[0] else 1.0) * float(guard[ts])
        trades, paid, eq = settle_day(settings, book, meta, ts, px, sc, params, e, "sim")
        trades_all += trades
        divs += paid
        rows.append(eq)
    eq = pd.DataFrame(rows)
    return {"strategy": which, "start": str(window[0].date()), "end": str(window[-1].date()), "capital": capital,
            "defense": use_defense, "fractional": params.fractional,
            "summary": _summary(eq, capital, trades_all, divs, meta),
            "equity": [{"date": r["date"], "equity": r["equity"], "bench": r["bench"], "exposure": r["exposure"]}
                       for r in rows],
            "trades": [{k: t.get(k) for k in ("date", "ticker", "name", "side", "shares", "price", "cost", "pnl")}
                       for t in reversed(trades_all)][:300]}


def _stats(v: pd.Series) -> dict:
    v = v.dropna()
    if len(v) < 2 or v.iloc[0] <= 0:
        return {}
    r = v.pct_change().dropna()
    years = max(len(r) / 252, 1 / 252)
    return {"end": round(float(v.iloc[-1]), 2), "max_drawdown": float((v / v.cummax() - 1).min()),
            "cagr": float((v.iloc[-1] / v.iloc[0]) ** (1 / years) - 1) if years >= 1 else None,
            "sharpe": float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else None}


def _summary(eq: pd.DataFrame, capital: float, trades: list[dict], divs: list[dict], meta: dict) -> dict:
    s, b = _stats(eq.set_index("date")["equity"]), _stats(eq.set_index("date")["bench"].astype(float))
    end, bend = s.get("end", capital), b.get("end")
    return {"end_value": end, "return": end / capital - 1,
            "bench_end": bend, "bench_return": bend / capital - 1 if bend else None,
            "max_drawdown": s.get("max_drawdown"), "bench_max_drawdown": b.get("max_drawdown"),
            "cagr": s.get("cagr"), "bench_cagr": b.get("cagr"), "sharpe": s.get("sharpe"),
            "trades": len(trades), "fees": round(sum(float(t.get("cost") or 0) for t in trades), 2),
            "fx_cost": round(float(meta.get("fx_cost_open", 0.0)), 2),
            "dividends": round(sum(float(d["amount"]) for d in divs), 2),
            "avg_exposure": float(eq["exposure"].mean()), "days": int(len(eq)),
            "end_krw": eq["equity_krw"].dropna().iloc[-1] if eq["equity_krw"].notna().any() else None}
