"""Downtrend defense: how much of the book to keep invested, from the market's own trend and volatility.

Decided before each session's open from closes up to the previous session (never later data):
- trend: when SPY closes below its ``sma_days`` moving average by more than ``band`` the market is in a
  downtrend and exposure drops to ``risk_off_exposure`` (cash); it comes back once SPY closes above the
  average by more than ``band`` (the band stops flip-flopping around the line)
- volatility target (optional): exposure is scaled by vol_target / realised volatility of SPY, capped at 1,
  so the book shrinks as markets get turbulent, which usually happens before the trend breaks
The result multiplies the news-based exposure. ``study`` replays the variants over the full history,
including 2008, 2020 and 2022, for the equal-weight book and for SPY itself.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import rules, strategy
from .config import Settings
from .store import Store

DEFAULTS = {"enabled": True, "benchmark": "SPY", "sma_days": 200, "band": 0.0, "risk_off_exposure": 0.0,
            "trend_days": [], "vol_target": 0.0, "vol_days": 20, "vol_floor": 0.0, "parking": ""}

CRISES = [  # SPY peak → trough (dates are the sessions on which the trough/peak closed)
    ("2008 금융위기", "2007-10-09", "2009-03-09"),
    ("2011 미국 신용등급 강등", "2011-04-29", "2011-10-03"),
    ("2015-16 중국·유가 충격", "2015-05-21", "2016-02-11"),
    ("2018 4분기 급락", "2018-09-20", "2018-12-24"),
    ("2020 코로나 폭락", "2020-02-19", "2020-03-23"),
    ("2022 금리 인상 약세장", "2022-01-03", "2022-10-12"),
    ("2025 관세 충격", "2025-02-19", "2025-04-08"),
]


def defense_cfg(settings: Settings) -> dict:
    return {**DEFAULTS, **settings.cfg.get("defense", {})}


def _trend_line(close: pd.Series, days: int, band: float, off: float) -> tuple[pd.Series, np.ndarray]:
    sma = close.rolling(days, min_periods=days).mean()
    trend = np.ones(len(close))
    on = True
    for i, (c, m) in enumerate(zip(close.to_numpy(), sma.to_numpy(), strict=True)):
        if np.isfinite(m):
            if on and c < m * (1 - band):
                on = False
            elif not on and c > m * (1 + band):
                on = True
        trend[i] = 1.0 if on else off
    return sma, trend


def state_after(close: pd.Series, dc: dict) -> pd.DataFrame:
    """For each close: the multiplier to use at the NEXT session's open, plus the inputs behind it.

    ``trend_days`` (e.g. [50, 100, 200]) averages the on/off trend over several moving averages, so exposure
    steps down a third at a time as the decline deepens and comes back sooner in a recovery (a lookback
    ensemble, as in time-series momentum studies), instead of all-or-nothing on the 200-day line."""
    close = close.dropna()
    band, off = float(dc["band"]), float(dc["risk_off_exposure"])
    sma, trend = _trend_line(close, int(dc["sma_days"]), band, off)
    days = [int(d) for d in (dc.get("trend_days") or [])]
    if days:
        lines = [_trend_line(close, d, band, off) for d in days]
        sma = lines[int(np.argmax(days))][0]  # the longest line is the one reported as "sma"
        # each line counts only once it has enough history: before that it keeps its weight at "on"
        trend = np.mean([t for _, t in lines], axis=0)
    out = pd.DataFrame({"close": close, "sma": sma, "trend": trend}, index=close.index)
    vt = float(dc["vol_target"])
    if vt > 0:
        vol = np.log(close).diff().rolling(int(dc["vol_days"])).std() * np.sqrt(252)
        out["vol"] = vol
        out["vol_mult"] = (vt / vol).clip(lower=float(dc["vol_floor"]), upper=1.0).fillna(1.0)
    else:
        out["vol_mult"] = 1.0
    out["mult"] = out["trend"] * out["vol_mult"]
    return out


def _need(dc: dict) -> int:
    return max([int(dc["sma_days"]), *[int(d) for d in (dc.get("trend_days") or [])]])


def benchmark_close(store: Store, dc: dict) -> pd.Series | None:
    """After-tax total-return closes of the defense benchmark (None if it has no data)."""
    closes = rules.price_panel(store, [dc["benchmark"]]).closes
    return closes[dc["benchmark"]].dropna() if dc["benchmark"] in closes.columns else None


def session_multipliers(close: pd.Series | None, sessions: pd.DatetimeIndex, dc: dict) -> pd.Series:
    """Multiplier for each session in ``sessions``, using closes strictly before it."""
    if close is None or len(close) < _need(dc):
        return pd.Series(1.0, index=sessions)
    st = state_after(close, dc)["mult"]
    pos = st.index.searchsorted(sessions, side="left") - 1  # last close strictly before each session
    vals = np.where(pos >= 0, st.to_numpy()[np.clip(pos, 0, None)], 1.0)
    return pd.Series(vals, index=sessions, dtype=float)


def live_state(settings: Settings, decision_date) -> dict:
    """Defense decision for ``decision_date`` (from closes before it), as stored in the daily signal."""
    dc = defense_cfg(settings)
    if not dc["enabled"]:
        return {"enabled": False, "multiplier": 1.0}
    close = benchmark_close(Store(settings.paths.db), dc)
    close = close[close.index < pd.Timestamp(decision_date)] if close is not None else pd.Series(dtype=float)
    if len(close) < _need(dc):
        return {"enabled": True, "multiplier": 1.0, "note": "이동평균을 낼 데이터 부족"}
    st = state_after(close, dc).iloc[-1]
    out = {"enabled": True, "benchmark": dc["benchmark"], "as_of": str(close.index[-1].date()),
           "close": round(float(st["close"]), 2), "sma": round(float(st["sma"]), 2), "sma_days": _need(dc),
           "gap": round(float(st["close"] / st["sma"] - 1), 4),
           "trend": "상승" if st["trend"] >= 1 else ("하락" if st["trend"] <= float(dc["risk_off_exposure"]) else "약세"),
           "trend_share": round(float(st["trend"]), 4), "multiplier": round(float(st["mult"]), 4)}
    if dc.get("trend_days"):
        out["trend_days"] = [int(d) for d in dc["trend_days"]]
    if "vol" in st and pd.notna(st.get("vol")):
        out["vol"], out["vol_target"] = round(float(st["vol"]), 4), float(dc["vol_target"])
    return out


# ── Study ────────────────────────────────────────────────────────────────────
VARIANTS = {
    "방어 없음": {"enabled": False},
    "200일선": {"sma_days": 200, "band": 0.0},
    "200일선 ±2%": {"sma_days": 200, "band": 0.02},
    "변동성 15% 목표": {"sma_days": 1, "band": 1.0, "vol_target": 0.15},
    "200일선 + 변동성 15%": {"sma_days": 200, "band": 0.0, "vol_target": 0.15},
    "200일선 + 변동성 15% + BIL": {"sma_days": 200, "band": 0.0, "vol_target": 0.15, "parking": "BIL"},
}


def _year_returns(eq: pd.Series) -> pd.Series:
    return eq.groupby(eq.index.year).apply(lambda x: x.iloc[-1] / x.iloc[0] - 1)


def _crisis(eq: pd.Series) -> dict:
    out = {}
    for name, a, b in CRISES:
        seg = eq[(eq.index >= pd.Timestamp(a)) & (eq.index <= pd.Timestamp(b))]
        out[name] = float(seg.iloc[-1] / seg.iloc[0] - 1) if len(seg) > 1 else None
    return out


def _summ(eq: pd.Series, expo: pd.Series, trades: int) -> dict:
    from .model import performance

    perf = performance(eq)
    yr = _year_returns(eq)
    calmar = perf["cagr"] / abs(perf["max_drawdown"]) if perf.get("max_drawdown") else None
    switches = int((expo.diff().abs() > 0.5).sum())
    return {**perf, "calmar": calmar, "worst_year": float(yr.min()), "worst_year_at": int(yr.idxmin()),
            "loss_years": int((yr < 0).sum()), "invested": float(expo.mean()), "switches": switches,
            "trades": trades, "crises": _crisis(eq)}


def study(settings: Settings, start: str = "2007-01-03") -> dict:
    """Every variant on (a) the equal-weight stock book with the strategy's costs, (b) SPY alone."""
    from .model import backtest, member_frame

    store = Store(settings.paths.db)
    params = strategy.Params.from_cfg(settings.cfg)
    params.fractional, params.max_positions = True, 0  # 0 = every index member that day
    params.entry_threshold = params.exit_threshold = -strategy.NO_LIMIT
    params.max_hold_days, params.rank_exit, params.rebalance_band = int(strategy.NO_LIMIT), 0, 0.5
    bench = defense_cfg(settings)["benchmark"]
    panel = rules.price_panel(store, list(dict.fromkeys(settings.history_tickers + [bench])))
    opens, closes = panel.opens, panel.closes
    idx = closes.index[closes.index >= pd.Timestamp(start)]
    stocks = [t for t in settings.history_tickers if t in closes.columns]
    held = closes.loc[idx, stocks].notna() & member_frame(settings, idx, stocks)
    ew_scores = held.astype(float).where(lambda x: x > 0) * 0.0
    spy_scores = pd.DataFrame({bench: 0.0}, index=idx)
    spy_params = strategy.Params(**{**params.__dict__, "max_positions": 1})
    out = {"start": str(idx[0].date()), "end": str(idx[-1].date()), "variants": {}, "stocks": len(stocks)}
    for name, v in VARIANTS.items():
        dc = {**DEFAULTS, **v}
        expo = (session_multipliers(closes[bench], idx, dc) if dc["enabled"] else pd.Series(1.0, index=idx))
        park = v.get("parking", "")
        p1 = strategy.Params(**{**params.__dict__, "parking": park})
        p2 = strategy.Params(**{**spy_params.__dict__, "parking": park})
        eq, tr = backtest(ew_scores, opens, closes, p1, expo)
        eq2, tr2 = backtest(spy_scores, opens, closes, p2, expo)
        out["variants"][name] = {"ew": _summ(eq["equity"], expo, len(tr)), "spy": _summ(eq2["equity"], expo, len(tr2))}
    return out


def render_study(res: dict) -> str:
    pct = lambda v: "-" if v is None else f"{v:+.1%}"  # noqa: E731
    lines = [f"# 하락장 방어 비교 ({res['start']} ~ {res['end']})", "",
             "모든 값은 세후 배당 재투자·수수료·슬리피지 포함. 신호는 전날 종가까지만 보고 다음 날 시가에 체결합니다.", ""]
    ew_label = f"균등보유 S&P 500 ({res.get('stocks', '?')}종목, 편입 기간만 · 제외된 종목 누락으로 생존 편향 일부 남음)"
    for book, label in (("ew", ew_label), ("spy", "SPY 하나만 (현실적 기준)")):
        lines += [f"## {label}", "", "| 방식 | 연수익률 | 최대낙폭 | 샤프 | 칼마 | 최악의 해 | 손실 연도 | 평균 투자비중 | 전환 횟수 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name, r in res["variants"].items():
            m = r[book]
            lines.append(f"| {name} | {pct(m['cagr'])} | {pct(m['max_drawdown'])} | {m['sharpe']:.2f} | "
                         f"{m['calmar']:.2f} | {pct(m['worst_year'])} ({m['worst_year_at']}) | {m['loss_years']} | "
                         f"{m['invested']:.0%} | {m['switches']} |")
        lines += ["", "| 하락 구간 (SPY 고점→저점) | " + " | ".join(res["variants"]) + " |",
                  "|---|" + "---|" * len(res["variants"])]
        for name, _, _ in CRISES:
            lines.append(f"| {name} | " + " | ".join(pct(r[book]["crises"][name]) for r in res["variants"].values()) + " |")
        lines.append("")
    return "\n".join(lines)
