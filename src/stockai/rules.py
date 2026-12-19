"""Rule-based strategy families that need no training: momentum rotation (ETFs or stocks), a dividend-yield
tilt, dividend timing (capture through the ex-date, the pre-ex-date run-up, the dividend-month premium) and
multi-factor stock scores from the literature (``factors.py``). The research loop tests them under the same
gate as the models.

Scores for decision date t use only what is known before t's open: closes through t-1, dividends already
paid, and announced ex-dividend dates. Ex-dates are declared weeks ahead, so the backtest treats an ex-date as
known ``lead`` (≤ 5) sessions in advance; live signals read Yahoo's announced calendar instead.

Dividends are credited net of withholding tax (``Store.dividend_tax``), which is what makes dividend capture
hard: the price drops by about the full dividend on the ex-date while the account keeps only 85 % of it.
The two timing rules that look further ahead never use an ex-date before it could have been announced: they
predict the next one from the stock's own past schedule (``ex_schedule``; Hartzmark & Solomon 2013 predict the
dividend month from the months 3, 6, 9 and 12 back).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from . import factors
from .config import Settings
from .features import adjusted_ohlc, read_stock
from .store import Store

LOG = logging.getLogger(__name__)
POST_HOLD = 1e-6  # score for "keep holding after the ex-date": above the exit threshold, below any entry threshold
RUNUP_LEAD = 10   # sessions before the predicted ex-date at which the run-up rule buys
STALE_PAYER = 400  # sessions after the last ex-date beyond which a stock no longer counts as a payer


@dataclass
class Panel:
    opens: pd.DataFrame       # total-return adjusted, date × ticker
    closes: pd.DataFrame      # total-return adjusted
    raw_close: pd.DataFrame   # as traded (for dividend yields)
    net_div: pd.DataFrame     # after-tax dividend per share on its ex-date row, 0 elsewhere
    volume: pd.DataFrame | None = None  # shares traded (the multi-factor earnings-announcement proxy)


def price_panel(store: Store, tickers: list[str]) -> Panel:
    opens, closes, raw, div, vol = {}, {}, {}, {}, {}
    for t in tickers:
        df = read_stock(store, t)
        if df.empty:
            continue
        a = adjusted_ohlc(df)
        opens[t], closes[t], raw[t], vol[t] = a["open"], a["close"], df["close"], df["volume"]
        div[t] = df["net_dividend"] if "net_dividend" in df else pd.Series(0.0, index=df.index)
    frame = lambda d: pd.DataFrame(d).sort_index()  # noqa: E731
    return Panel(frame(opens), frame(closes), frame(raw), frame(div).fillna(0.0), frame(vol))


def universe(settings: Settings, which: str | list[str]) -> list[str]:
    """Tickers of a rule's universe: a named group or an explicit list (the "hold" rule). Stocks include former
    index members; their scores are masked outside the membership periods (``member_scores``)."""
    if isinstance(which, list):
        return list(which)
    stocks = list(settings.history_tickers)
    etfs = [e["ticker"] for e in settings.etfs]
    income = [e["ticker"] for e in settings.etfs if e.get("category") == "배당"]
    return {"stock": stocks, "etf": etfs, "all": stocks + [e for e in etfs if e not in stocks],
            "income": stocks + [e for e in income if e not in stocks]}[which]


def rule_specs() -> list[dict]:
    specs = [{"rule": "momentum", "lookback": lb, "universe": u} for u in ("etf", "stock") for lb in (63, 126, 252, 0)]
    specs += [{"rule": "multifactor", "blend": b, "universe": "stock"} for b in factors.BLENDS]
    specs += [{"rule": "div_yield", "universe": u} for u in ("stock", "income")]
    specs += [{"rule": "div_capture", "lead": lead, "post": post, "universe": u}
              for u in ("stock", "income") for lead, post in ((1, 0), (2, 0), (3, 0), (5, 0), (2, 3), (5, 5))]
    specs += [{"rule": "div_runup", "lead": RUNUP_LEAD, "universe": "stock"}, {"rule": "div_month", "universe": "stock"}]
    return specs


def _rank(k: int, exit_mult: float, entry: float, exit_: float, band: float = 0.5) -> dict:
    return {"max_positions": k, "entry_threshold": entry, "exit_threshold": exit_, "max_hold_days": int(1e9),
            "rank_exit": int(round(k * exit_mult)) if exit_mult else 0, "rebalance_band": band}


def rule_portfolios(spec: dict) -> list[dict]:
    no = -1e9
    if spec["rule"] == "momentum" and spec["universe"] == "etf":
        # absolute momentum (only ETFs that rose; the rest stays in cash) and plain relative momentum
        return [_rank(1, 2, 0.0, 0.0), _rank(2, 2, 0.0, 0.0), _rank(3, 2, 0.0, 0.0), _rank(3, 2, no, no),
                _rank(5, 1.6, 0.0, 0.0)]
    if spec["rule"] == "momentum":
        return [_rank(5, 2, no, no), _rank(10, 2, no, no), _rank(10, 2, 0.0, 0.0)]
    if spec["rule"] == "div_yield":
        return [_rank(5, 2, no, no), _rank(10, 2, no, no), _rank(15, 1.7, no, no)]
    if spec["rule"] == "multifactor":
        # about a decile / half-quintile / quintile of the ~500 members; a holding is sold only once its rank
        # falls well outside the book (hysteresis keeps the slow-moving factor books' turnover low)
        return [_rank(10, 2, no, no), _rank(25, 2, no, no), _rank(50, 1.6, no, no)]
    if spec["rule"] == "div_month":
        # the month's predicted payers by yield; a holding is sold once its dividend month is over
        return [_rank(k, 0, 0.001, 0.0) for k in (10, 25, 50)]
    # dividend capture / run-up: enter when an ex-date is coming (≥ 0.1 % net yield), leave on the rule's exit day
    return [_rank(k, 0, 0.001, 0.0, band=0.0) for k in (3, 5, 10)]


def member_scores(scores: pd.DataFrame, membership: dict) -> pd.DataFrame:
    """Blank the scores of stocks on dates when they were not index members (ETFs have no membership: kept)."""
    from .universe import member_mask

    out = scores.copy()
    for t in out.columns:
        if t in membership:
            out[t] = out[t].where(member_mask(membership[t], out.index).to_numpy())
    return out


def describe_rule(spec: dict, port: dict) -> str:
    if spec["rule"] == "hold":
        return f"{', '.join(spec['universe'])} 보유 (균등보유를 ETF 하나로)"
    u = {"etf": "ETF", "stock": "종목", "all": "종목+ETF", "income": "종목+배당ETF"}[spec["universe"]]
    k = port["max_positions"]
    if spec["rule"] == "momentum":
        lb = {63: "3개월", 126: "6개월", 252: "12개월", 0: "3·6·12개월 평균"}[spec["lookback"]]
        mode = "절대모멘텀(하락 시 현금)" if port["entry_threshold"] == 0.0 else "상대모멘텀"
        return f"{u} {lb} 모멘텀 상위 {k}개 · {mode}"
    if spec["rule"] == "div_yield":
        return f"{u} 세후 배당수익률 상위 {k}개 보유"
    if spec["rule"] == "multifactor":
        return f"멀티팩터({factors.BLENDS[spec['blend']]['short']}) 상위 {k}종목 · 순위 {port['rank_exit']}위 밖 매도"
    if spec["rule"] == "div_runup":
        return f"배당락 전 상승: {u} 예상 배당락 {spec['lead']}거래일 전 매수, 배당락 전날 매도(배당은 안 받음) (최대 {k}개)"
    if spec["rule"] == "div_month":
        return f"배당 예정 월: {u} 3·6·9·12개월 전 일정상 이번 달 배당락 예정 종목 중 세후 배당수익률 상위 {k}개 (월 1회)"
    post = f", 배당락 후 {spec['post']}일 더 보유" if spec["post"] else ", 배당락일 매도"
    return f"배당 캡처: {u} 배당락 {spec['lead']}거래일 전 매수{post} (최대 {k}개)"


def horizon(spec: dict) -> int:
    """Forward return horizon (sessions) used to measure the rule's ranking skill (IC)."""
    if spec["rule"] == "hold":
        return 20
    if spec["rule"] == "div_runup":
        return max(1, int(spec["lead"]) - 1)
    return spec.get("lead", 1) + spec.get("post", 0) if spec["rule"] == "div_capture" else 20


def ex_schedule(net_div: pd.DataFrame, idx: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sessions from each row of ``idx`` to the stock's next ex-date as predicted from its past ex-dates only
    (the last one + the median of up to four previous gaps), and the net dividend paid last time. An ex-date on
    row d is used from d + 1 on; stocks with fewer than two past ex-dates, or none for ``STALE_PAYER``
    sessions, get no prediction."""
    div = net_div.reindex(idx).fillna(0.0)
    pos = np.arange(len(idx))
    ahead = np.full(div.shape, np.nan)
    amount = np.full(div.shape, np.nan)
    for j, t in enumerate(div.columns):
        v = div[t].to_numpy()
        ex = np.flatnonzero(v > 0)
        if len(ex) < 2:
            continue
        gaps = np.diff(ex)
        pred = np.array([np.nan] + [ex[k] + np.median(gaps[max(0, k - 4):k]) for k in range(1, len(ex))])
        last = np.searchsorted(ex, pos, side="left") - 1  # last ex-date strictly before the row
        ok = last >= 1
        ok[ok] &= (pos[ok] - ex[last[ok]]) <= STALE_PAYER
        ahead[ok, j] = pred[last[ok]] - pos[ok]
        amount[ok, j] = v[ex[last[ok]]]
    return pd.DataFrame(ahead, index=idx, columns=div.columns), pd.DataFrame(amount, index=idx, columns=div.columns)


def dividend_month(net_div: pd.DataFrame, raw_prev: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Trailing 12-month net yield of the stocks predicted to go ex-dividend this calendar month (an ex-date
    3, 6, 9 or 12 months earlier, Hartzmark & Solomon 2013), 0 for the rest; held from the month's first
    session."""
    div = net_div.reindex(idx).fillna(0.0)
    per = idx.year * 12 + idx.month
    paid = (div > 0).groupby(per).any().reindex(np.arange(per.min(), per.max() + 1), fill_value=False)
    pred = paid.shift(3, fill_value=False)
    for lag in (6, 9, 12):
        pred |= paid.shift(lag, fill_value=False)
    flag = pd.DataFrame(pred.loc[per].to_numpy(dtype=bool), index=idx, columns=div.columns)
    trailing = div.rolling(252, min_periods=200).sum().shift(1) / raw_prev
    score = trailing.where(flag & (trailing > 0), 0.0).where(trailing.notna())
    return factors.monthly(score, raw_prev.notna())


def _momentum(prev: pd.DataFrame, lookback: int) -> pd.DataFrame:
    if lookback:
        return prev / prev.shift(lookback) - 1
    parts = [prev / prev.shift(n) - 1 for n in (63, 126, 252)]
    return sum(parts) / 3


def rule_scores(spec: dict, panel: Panel, tickers: list[str], dates, membership: dict | None = None) -> pd.DataFrame:
    """Scores (index = decision dates, columns = tickers) from data available before each date's open.
    ``membership`` (ticker → index membership periods) lets cross-sectional rules rank a stock only against
    that day's members; the other rules ignore it (``member_scores`` blanks non-members afterwards)."""
    cols = [t for t in tickers if t in panel.closes.columns]
    idx = panel.closes.index.union(pd.DatetimeIndex(dates))
    closes = panel.closes[cols].reindex(idx)
    prev = closes.ffill(limit=5).shift(1)
    if spec["rule"] == "hold":  # always hold every listed symbol that has a price
        out = prev.notna().astype(float).where(prev.notna())
    elif spec["rule"] == "momentum":
        out = _momentum(prev, int(spec["lookback"]))
    elif spec["rule"] == "multifactor":
        out = factors.multifactor_scores(panel, cols, idx, spec["blend"], membership)
    elif spec["rule"] == "div_runup":
        raw_prev = panel.raw_close[cols].reindex(idx).ffill(limit=5).shift(1)
        div = panel.net_div[cols].reindex(idx).fillna(0.0)
        ahead, amount = ex_schedule(panel.net_div[cols], idx)
        lead = int(spec["lead"])
        # sell the session before the ex-date (announced by then): the run-up without the taxed dividend
        ex_now = (div > 0) | (div.shift(-1).fillna(0.0) > 0)
        live = (ahead >= 1) & (ahead <= lead) & (amount / raw_prev >= 0.001) & ~ex_now
        out = (ahead / lead).where(live, 0.0).where(prev.notna())  # the freshest window first
    elif spec["rule"] == "div_month":
        raw_prev = panel.raw_close[cols].reindex(idx).ffill(limit=5).shift(1)
        out = dividend_month(panel.net_div[cols], raw_prev, idx)
    elif spec["rule"] == "div_yield":
        raw_prev = panel.raw_close[cols].reindex(idx).ffill(limit=5).shift(1)
        div = panel.net_div[cols].reindex(idx).fillna(0.0)
        trailing = div.rolling(252, min_periods=200).sum().shift(1)
        out = trailing / raw_prev
    else:
        raw_prev = panel.raw_close[cols].reindex(idx).ffill(limit=5).shift(1)
        ev = panel.net_div[cols].reindex(idx).fillna(0.0) / raw_prev  # net yield on each ex-date row
        lead, post = int(spec["lead"]), int(spec["post"])
        upcoming = sum(ev.shift(-k).fillna(0.0) for k in range(1, lead + 1))
        out = upcoming
        if post:
            after = ev.fillna(0.0).rolling(post, min_periods=1).sum() > 0
            out = out.where(out > 0, after.astype(float) * POST_HOLD)
        out = out.where(prev.notna())
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.reindex(pd.DatetimeIndex(dates))


def live_capture_scores(spec: dict, panel: Panel, tickers: list[str], decision: date,
                        announced: dict[str, str]) -> dict[str, float]:
    """Dividend-capture scores for a live decision date from Yahoo's announced ex-dates. The amount is
    estimated by the last dividend paid."""
    out: dict[str, float] = {}
    d = np.datetime64(decision)
    for t in tickers:
        if t not in panel.raw_close.columns:
            continue
        raw = panel.raw_close[t].dropna()
        div = panel.net_div[t]
        paid = div[div > 0]
        score = 0.0
        ex = announced.get(t)
        if ex and len(paid) and len(raw):
            ahead = int(np.busday_count(d, np.datetime64(ex)))
            if 1 <= ahead <= int(spec["lead"]):
                score = float(paid.iloc[-1] / raw.iloc[-1])
        if not score and spec["post"] and len(paid):
            since = int(np.busday_count(np.datetime64(paid.index[-1].date()), d))
            if 0 <= since < int(spec["post"]):
                score = POST_HOLD
        out[t] = score
    return out


def live_runup_exit(scores: dict[str, float], decision: date, announced: dict[str, str]) -> dict[str, float]:
    """Run-up scores for a live decision date: the backtest's 'ex-date today or tomorrow → sell' check, read from
    Yahoo's announced ex-dates (the stored history ends the session before)."""
    d = np.datetime64(decision)
    out = dict(scores)
    for t, ex in announced.items():
        if t in out and ex and int(np.busday_count(d, np.datetime64(ex))) <= 1:
            out[t] = 0.0
    return out


def rule_ic(scores: pd.DataFrame, panel: Panel, h: int) -> float | None:
    """Mean daily Spearman correlation between scores and the next ``h`` sessions' open-to-open return."""
    opens = panel.opens[scores.columns]
    fwd = (opens.shift(-h) / opens - 1).reindex(scores.index)
    s_rank = scores.rank(axis=1)
    f_rank = fwd.where(scores.notna()).rank(axis=1)
    ok = (scores.notna().sum(axis=1) >= 5) & (scores.nunique(axis=1) > 1)
    if not ok.any():
        return None
    ic = s_rank[ok].corrwith(f_rank[ok], axis=1).dropna()
    return float(ic.mean()) if len(ic) else None
