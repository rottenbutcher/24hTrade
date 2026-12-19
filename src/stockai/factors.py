"""Literature factors for US stocks from free, point-in-time data, and multi-factor scores that combine them.

A characteristic for decision date t uses closes, volume and dividends through t-1 only (decisions are made
before t's open). Stocks are ranked only against that day's index members (universe/sp500.csv), so a stock
that joined the S&P 500 later never shapes earlier rankings.

Factors (higher = more attractive according to the paper; ``FACTORS`` holds the definitions shown in the app):

- momentum: 12-1 month return (Jegadeesh & Titman 1993; Carhart 1997), residual momentum (Blitz, Huij &
  Martens 2011), nearness to the 52-week high (George & Hwang 2004)
- low risk: low volatility (Ang, Hodrick, Xing & Zhang 2006; Blitz & van Vliet 2007), low beta with the
  Frazzini & Pedersen (2014) estimator (betting against beta)
- value (price-based stand-ins): trailing after-tax dividend yield (Litzenberger & Ramaswamy 1979; Fama &
  French 1988), long-term reversal (De Bondt & Thaler 1985; Fama & French 1996 show HML captures it)
- earnings: the market-adjusted return around each stock's most unusual volume day of the last quarter, a
  stand-in for the earnings-announcement return that drives post-earnings drift (Bernard & Thomas 1989;
  Chan, Jegadeesh & Lakonishok 1996)
- short-term reversal (Jegadeesh 1990; Lehmann 1990): computed and shown, but kept out of the composites
  because its monthly turnover costs more than its large-cap premium (Avramov, Chordia & Goyal 2006)

Not included, and why (data checked 2026-12):
- book-to-market, earnings yield, gross profitability (Novy-Marx 2013), RMW/CMA (Fama & French 2015), quality
  minus junk (Asness, Frazzini & Pedersen 2019) and standardized unexpected earnings need financial statements
  as they were known on each date. Yahoo serves only the last 4-5 years and no filing dates, so using them
  for 2005-2021 would leak restated or not-yet-filed numbers. SEC EDGAR XBRL has filing dates from 2009 but
  asks every client for a contact address and about 1 GB of downloads. Low beta and low volatility are QMJ's
  "safety" leg; dividend yield and long-term reversal stand in for value.
- size (Banz 1981) needs shares outstanding by date (Yahoo keeps today's only); inside the S&P 500 the
  spread is small and the premium has been weak since publication.

Combinations (``BLENDS``): every factor is turned into a cross-sectional rank among that day's members, the
factors of a style group are averaged and ranked again, then (scores are refreshed on each month's first session
and held for the month, like the literature's monthly-rebalanced factor portfolios)
- ``equal``: the average of the four style groups (1/N: nothing is fitted)
- ``ic``: weights = each group's trailing 3-year mean rank IC against the next 21 sessions, floored at 0 and
  used only once those 21 sessions have passed (walk-forward; equal weights until a year of ICs exists)
- ``conservative``: the "Conservative Formula" of van Vliet & Blitz (2018): the less volatile half of the
  members (3-year volatility), ranked by 12-1 momentum and payout (dividend) yield

The weekly research loop tests these as rule candidates under the same gates as every other strategy; nothing
here is adopted without out-of-sample evidence. ``study`` replays them over the whole history.
"""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Factor:
    id: str
    label: str
    group: str
    definition: str
    reference: str


FACTORS: tuple[Factor, ...] = (
    Factor("mom12_1", "모멘텀 12-1개월", "momentum", "최근 12개월 수익률 (마지막 1개월 제외)",
           "Jegadeesh & Titman (1993, JF); Carhart (1997, JF)"),
    Factor("resmom", "잔차 모멘텀", "momentum", "시장 움직임을 뺀 12-1개월 수익률 ÷ 그 변동성",
           "Blitz, Huij & Martens (2011, J. Empirical Finance)"),
    Factor("high52", "52주 고가 근접도", "momentum", "현재가 ÷ 최근 52주 최고가",
           "George & Hwang (2004, JF)"),
    Factor("lowvol", "저변동성", "lowrisk", "최근 1년 일간 변동성 (낮을수록 높은 점수)",
           "Ang, Hodrick, Xing & Zhang (2006, JF); Blitz & van Vliet (2007, JPM)"),
    Factor("lowbeta", "저베타 (BAB)", "lowrisk",
           "베타 = 5년 3일 수익률 상관 × 1년 변동성 비율, 1 쪽으로 40% 수축 (낮을수록 높은 점수)",
           "Frazzini & Pedersen (2014, JFE)"),
    Factor("divyield", "배당수익률", "value", "최근 12개월 세후 배당 ÷ 주가 (재무제표 대신 쓰는 가치 지표)",
           "Litzenberger & Ramaswamy (1979, JFE); Fama & French (1988, JFE)"),
    Factor("ltrev", "장기 반전", "value", "5년 전~1년 전 수익률 (낮을수록 높은 점수: 가치주 성격)",
           "De Bondt & Thaler (1985, JF); Fama & French (1996, JF)"),
    Factor("ear", "실적 발표 반응", "earnings",
           "최근 3개월 중 거래량이 가장 튄 날 전후 3일의 시장 대비 수익률 (실적 발표 후 표류의 가격 기반 대용치)",
           "Bernard & Thomas (1989, JAR); Chan, Jegadeesh & Lakonishok (1996, JF)"),
    Factor("strev", "단기 반전", "reversal", "최근 1개월 수익률 (낮을수록 높은 점수). 회전율이 커서 복합 점수에서 제외",
           "Jegadeesh (1990, JF); Lehmann (1990, QJE)"),
)
GROUPS = {"momentum": "모멘텀", "lowrisk": "저위험", "value": "가치(대용)", "earnings": "실적 반응",
          "reversal": "단기 반전"}
COMPOSITE_GROUPS = ("momentum", "lowrisk", "value", "earnings")
BLENDS = {
    "equal": {"short": "균등", "label": "4개 스타일(모멘텀·저위험·가치·실적 반응) 균등 가중"},
    "ic": {"short": "IC 가중", "label": "스타일별 최근 3년 예측력(IC)으로 가중, 음수는 0"},
    "conservative": {"short": "보수적 공식", "label": "변동성 낮은 절반 중 모멘텀·배당수익률 상위 (van Vliet & Blitz 2018)"},
}
MIN_GROUPS = 2        # a stock needs at least two style groups for a composite score
MIN_NAMES = 3         # ranks need at least this many stocks on the day
IC_HORIZON = 21       # forward sessions for the IC weights (one month)
IC_WINDOW = 756       # trailing sessions of ICs averaged (three years) ...
IC_MIN = 252          # ... once at least one year exists; equal weights before that
EAR_WINDOW = 63       # one quarter: the latest earnings announcement for nearly every S&P 500 stock


# ── Helpers ──────────────────────────────────────────────────────────────────
def _known(frame: pd.DataFrame) -> pd.DataFrame:
    """What is known before each row's open: the previous row (prices carried over at most 5 missing days)."""
    return frame.ffill(limit=5).shift(1)


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    if k == 0:
        return a
    out = np.full_like(a, np.nan)
    if k > 0:
        out[k:] = a[:-k]
    else:
        out[:k] = a[-k:]
    return out


def _mean(frames: list[pd.DataFrame], min_count: int = 1) -> pd.DataFrame:
    stack = np.stack([f.to_numpy(dtype=float) for f in frames])
    cnt = np.isfinite(stack).sum(axis=0)
    total = np.where(np.isfinite(stack), stack, 0.0).sum(axis=0)
    out = np.where(cnt >= min_count, total / np.maximum(cnt, 1), np.nan)
    return pd.DataFrame(out, index=frames[0].index, columns=frames[0].columns)


def rank_z(x: pd.DataFrame, min_names: int = MIN_NAMES) -> pd.DataFrame:
    """Each row's cross-sectional rank as a uniform score with unit variance (about -1.73 .. +1.73): robust to
    outliers and comparable across factors. Rows with fewer than ``min_names`` values are left empty."""
    n = x.notna().sum(axis=1)
    u = (x.rank(axis=1) - 0.5).div(n.replace(0, np.nan), axis=0) - 0.5
    u = u * math.sqrt(12)
    u.loc[n < min_names] = np.nan
    return u


def member_frame(membership: dict | None, index: pd.DatetimeIndex, cols: list[str]) -> pd.DataFrame | None:
    """True where the stock was an index member on that date (symbols without a membership record: always)."""
    if not membership:
        return None
    from .universe import member_mask

    ones = np.ones(len(index), dtype=bool)
    return pd.DataFrame({t: member_mask(membership[t], index).to_numpy() if t in membership else ones for t in cols},
                        index=index)


# ── Characteristics ──────────────────────────────────────────────────────────
def announcement_return(ar: pd.DataFrame, volume: pd.DataFrame, inside: pd.DataFrame,
                        window: int = EAR_WINDOW) -> pd.DataFrame:
    """Market-adjusted return over the 3 sessions around each stock's most unusual volume session among the last
    ``window`` (its earnings announcement, for most S&P 500 stocks). Volume is measured against the stock's own
    past year and then against that day's median member, so index rebalancing or option-expiry days, when every
    stock trades heavily, do not count as news. Both inputs are on the known-before-the-open basis (row t holds
    session t-1), so the window never reaches past t-1."""
    normal = volume.rolling(252, min_periods=60).mean().shift(1)
    rv = volume / normal.where(normal > 0)
    rv = rv.div(rv.where(inside).median(axis=1), axis=0)
    a = ar.to_numpy(dtype=float)
    v = rv.to_numpy(dtype=float)
    best = np.full(v.shape, -np.inf)
    out = np.full(v.shape, np.nan)
    for k in range(window):
        vk = _shift(v, k)
        around = _shift(a, k + 1) + _shift(a, k) + (_shift(a, k - 1) if k else 0.0)  # k = 0: the next day is t
        upd = vk > best  # NaN never wins
        best = np.where(upd, vk, best)
        out = np.where(upd, around, out)
    return pd.DataFrame(out, index=ar.index, columns=ar.columns)


def characteristics(closes: pd.DataFrame, raw_close: pd.DataFrame | None = None, volume: pd.DataFrame | None = None,
                    net_div: pd.DataFrame | None = None, members: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Raw factor values on each row's decision date (data through the previous row), blank outside membership.
    ``closes``: total-return adjusted; ``raw_close``/``net_div``: as traded and after-tax dividends on ex-dates."""
    P = _known(closes)
    priced = P.notna() & (P > 0)
    if members is not None:
        priced_members = members.reindex(index=P.index, columns=P.columns, fill_value=False).astype(bool)
        inside = priced & priced_members
    else:
        inside = priced
    lp = np.log(P.where(priced))
    r = lp.diff()                                   # log return of the previous session
    mkt = r.where(inside).mean(axis=1)              # equal-weight return of that day's members
    out: dict[str, pd.DataFrame] = {}
    out["mom12_1"] = lp.shift(21) - lp.shift(252)
    var_m = mkt.rolling(252, min_periods=120).var()
    beta_ols = r.rolling(252, min_periods=120).cov(mkt).div(var_m, axis=0)
    lagged = (r - beta_ols.shift(1).mul(mkt, axis=0)).shift(21)  # market-residual returns, skipping a month
    out["resmom"] = lagged.rolling(231, min_periods=150).sum() / (
        lagged.rolling(231, min_periods=150).std() * math.sqrt(231))
    out["high52"] = P / P.rolling(252, min_periods=200).max()
    out["lowvol"] = -r.rolling(252, min_periods=200).std()
    # Frazzini & Pedersen: correlation from 5 years of overlapping 3-day returns (at least 3), volatilities from
    # one year of daily returns, beta shrunk 40 % toward 1
    sd_ratio = r.rolling(252, min_periods=120).std().div(mkt.rolling(252, min_periods=120).std(), axis=0)
    rho = r.rolling(3).sum().rolling(1260, min_periods=750).corr(mkt.rolling(3).sum())
    out["lowbeta"] = -(0.6 * rho * sd_ratio + 0.4)
    if net_div is not None and raw_close is not None:
        div = net_div.reindex(index=P.index, columns=P.columns).fillna(0.0)
        trailing = div.rolling(252, min_periods=200).sum().shift(1)  # dividends already paid before t
        raw = _known(raw_close.reindex(index=P.index, columns=P.columns))
        out["divyield"] = trailing / raw.where(raw > 0)
    out["ltrev"] = -(lp.shift(252) - lp.shift(1260))
    if volume is not None:
        vol = _known(volume.reindex(index=P.index, columns=P.columns).where(lambda x: x > 0))
        out["ear"] = announcement_return(r.sub(mkt, axis=0), vol, inside)
    out["strev"] = -(lp - lp.shift(21))
    out["vol3y"] = r.rolling(756, min_periods=252).std()  # for the conservative formula (not a factor itself)
    return {k: v.replace([np.inf, -np.inf], np.nan).where(inside) for k, v in out.items()}


def group_scores(chars: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Rank score of each style group: the average of its factors' ranks, ranked again."""
    out = {}
    for g in GROUPS:
        parts = [rank_z(chars[f.id]) for f in FACTORS if f.group == g and f.id in chars]
        if parts:
            out[g] = rank_z(_mean(parts)) if len(parts) > 1 else parts[0]
    return out


def rank_ic(score: pd.DataFrame, fwd: pd.DataFrame, min_names: int = 20) -> pd.Series:
    """Daily Spearman correlation between a score and forward returns across the stocks that have both."""
    both = score.notna() & fwd.notna()
    a = score.where(both).rank(axis=1)
    b = fwd.where(both).rank(axis=1)
    a = a.sub(a.mean(axis=1), axis=0)
    b = b.sub(b.mean(axis=1), axis=0)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    ic = (a * b).sum(axis=1) / den.replace(0, np.nan)
    return ic.where(both.sum(axis=1) >= min_names)


def ic_weights(groups: dict[str, pd.DataFrame], fwd: pd.DataFrame) -> pd.DataFrame:
    """Per-date group weights: trailing mean IC known by then (the IC of date s needs s + IC_HORIZON), floored
    at 0; equal weights while no group has a positive record."""
    ics = pd.DataFrame({g: rank_ic(s, fwd) for g, s in groups.items()})
    w = ics.rolling(IC_WINDOW, min_periods=IC_MIN).mean().shift(IC_HORIZON).clip(lower=0.0)
    w.loc[~(w.sum(axis=1) > 0)] = 1.0
    return w


def weighted(groups: dict[str, pd.DataFrame], w: pd.DataFrame | None = None) -> pd.DataFrame:
    keys = list(groups)
    first = groups[keys[0]]
    num = pd.DataFrame(0.0, index=first.index, columns=first.columns)
    den = num.copy()
    cnt = num.copy()
    for g in keys:
        wg = w[g] if w is not None else pd.Series(1.0, index=first.index)
        ok = groups[g].notna()
        num += groups[g].fillna(0.0).mul(wg, axis=0)
        den += ok.astype(float).mul(wg, axis=0)
        cnt += ok.astype(float)
    return rank_z((num / den.where(den > 0)).where(cnt >= MIN_GROUPS))


def conservative(chars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """van Vliet & Blitz (2018): keep the less volatile half (3-year volatility), rank by momentum and payout."""
    low = chars["vol3y"].rank(axis=1, pct=True) <= 0.5
    parts = [rank_z(chars[k].where(low)) for k in ("mom12_1", "divyield") if k in chars]
    return _mean(parts).where(low & chars["mom12_1"].notna())


def monthly(score: pd.DataFrame, inside: pd.DataFrame) -> pd.DataFrame:
    """Hold the scores of each month's first session for the whole month, as the literature's factor portfolios
    are rebalanced monthly (re-ranking every day churned the book on noise: 300-1,700 % turnover a year). A stock
    that leaves the index or stops trading mid-month drops out at once; one that joins waits for the next month."""
    idx = score.index
    per = idx.year * 12 + idx.month
    first = np.r_[True, per[1:] != per[:-1]]
    held = score.loc[first].reindex(idx, method="ffill")
    return held.where(inside.reindex(index=idx, columns=score.columns, fill_value=False))


# ── Scores for the rule strategies ──────────────────────────────────────────
@dataclass
class Prepared:
    chars: dict[str, pd.DataFrame]
    groups: dict[str, pd.DataFrame]
    fwd: pd.DataFrame          # log return from the decision basis (close t-1) to the close IC_HORIZON later
    members: pd.DataFrame | None
    inside: pd.DataFrame       # priced before the open and an index member that day


_CACHE: dict = {}


def prepare(panel, cols: list[str], idx: pd.DatetimeIndex, membership: dict | None = None) -> Prepared:
    """Characteristics and group ranks of ``cols`` on rows ``idx`` (cached: the blends of one run share them)."""
    key = (tuple(cols), len(idx), idx[0], idx[-1], id(membership))
    hit = _CACHE.get("last")
    if hit is not None and hit[0] is panel and hit[1] == key:
        return hit[2]
    members = member_frame(membership, idx, cols)
    take = lambda f: f[cols].reindex(idx) if f is not None else None  # noqa: E731
    chars = characteristics(take(panel.closes), take(panel.raw_close), take(getattr(panel, "volume", None)),
                            take(panel.net_div), members)
    known = _known(take(panel.closes))
    inside = known.notna() & (known > 0)
    if members is not None:
        inside &= members
    lp = np.log(known.where(known > 0))
    prep = Prepared(chars, group_scores(chars), lp.shift(-IC_HORIZON) - lp, members, inside)
    _CACHE["last"] = (panel, key, prep)
    return prep


def multifactor_scores(panel, cols: list[str], idx: pd.DatetimeIndex, blend: str,
                       membership: dict | None = None) -> pd.DataFrame:
    """Composite score (higher = buy first) for every row of ``idx``, refreshed on each month's first session;
    blank for non-members."""
    prep = prepare(panel, cols, idx, membership)
    groups = {g: prep.groups[g] for g in COMPOSITE_GROUPS if g in prep.groups}
    if blend == "conservative":
        score = conservative(prep.chars)
    elif blend == "equal":
        score = weighted(groups)
    elif blend == "ic":
        score = weighted(groups, ic_weights(groups, prep.fwd))
    else:
        raise ValueError(f"알 수 없는 결합 방식: {blend}")
    return monthly(score, prep.inside)


# ── Today's percentiles (base.json → the app's 계수 tab) ─────────────────────
def _display(fid: str, v: float) -> str:
    if fid == "mom12_1":
        return f"12-1개월 {math.exp(v) - 1:+.1%}"
    if fid == "resmom":
        return f"잔차 수익/위험 {v:+.2f}"
    if fid == "high52":
        return f"52주 고가 대비 {v - 1:+.1%}"
    if fid == "lowvol":
        return f"연 변동성 {-v * math.sqrt(252):.0%}"
    if fid == "lowbeta":
        return f"β {-v:.2f}"
    if fid == "divyield":
        return f"세후 {v:.2%}"
    if fid == "ltrev":
        return f"5년~1년 전 {math.exp(-v) - 1:+.0%}"
    if fid == "ear":
        return f"발표 전후 3일 시장 대비 {v:+.1%}"
    if fid == "strev":
        return f"1개월 {math.exp(-v) - 1:+.1%}"
    return f"{v:.4g}"


def catalog() -> dict:
    return {"factors": {f.id: asdict(f) for f in FACTORS}, "groups": GROUPS,
            "composite_groups": list(COMPOSITE_GROUPS), "blends": BLENDS}


def snapshot(settings, store=None) -> dict:
    """Each current member's percentile (0-100, 100 = most attractive) on every factor, style group and the
    equal-weight composite, as of the latest close."""
    from .rules import price_panel
    from .store import Store

    store = store or Store(settings.paths.db)
    tickers = list(settings.tickers)
    panel = price_panel(store, tickers)
    if panel.closes.empty:
        return {**catalog(), "as_of": None, "stocks": {}}
    last = panel.closes.index.max()
    idx = panel.closes.index.union(pd.DatetimeIndex([last + pd.offsets.BDay(1)]))  # the next decision date
    cols = [t for t in tickers if t in panel.closes.columns]
    prep = prepare(panel, cols, idx)
    groups = {g: prep.groups[g] for g in COMPOSITE_GROUPS if g in prep.groups}
    comp = weighted(groups).iloc[-1] if groups else pd.Series(dtype=float)

    def pct(row: pd.Series) -> pd.Series:
        return (row / math.sqrt(12) + 0.5) * 100  # rank score back to a percentile

    fac = {f.id: prep.chars[f.id].iloc[-1] for f in FACTORS if f.id in prep.chars}
    fac_pct = {k: pct(rank_z(v.to_frame().T).iloc[0]) for k, v in fac.items()}
    grp_pct = {g: pct(s.iloc[-1]) for g, s in prep.groups.items()}
    comp_pct = pct(comp)
    order = comp.rank(ascending=False)
    n = int(comp.notna().sum())
    stocks = {}
    for t in cols:
        def num(s: pd.Series, d: int = 0):
            v = s.get(t)
            return None if v is None or pd.isna(v) else round(float(v), d)
        stocks[t] = {
            "pct": {k: num(v) for k, v in fac_pct.items()},
            "value": {k: _display(k, float(v[t])) for k, v in fac.items() if pd.notna(v.get(t))},
            "groups": {g: num(v) for g, v in grp_pct.items()},
            "composite": num(comp_pct), "rank": None if pd.isna(order.get(t)) else int(order[t]), "n": n,
        }
    return {**catalog(), "as_of": str(last.date()), "stocks": stocks}


# ── Study: 2006 → today, against equal weight, RSP and SPY ──────────────────
STUDY_YEARS = (2008, 2020, 2022)
STUDY_CRISES = ("2008 금융위기", "2020 코로나 폭락", "2022 금리 인상 약세장")
PERIODS = (("2006~2015", "2006-01-01", "2015-12-31"), ("2016~현재", "2016-01-01", None))


def _segment(eq: pd.Series, a: str, b: str | None) -> pd.Series:
    seg = eq[eq.index >= pd.Timestamp(a)]
    return seg[seg.index <= pd.Timestamp(b)] if b else seg


def _book_metrics(eq: pd.Series, trades: list[dict]) -> dict:
    from .defense import CRISES
    from .model import performance

    perf = performance(eq)
    r = eq.pct_change().dropna()
    years = max(len(r) / 252, 1e-9)
    traded = sum(float(t["shares"]) * float(t["price"]) for t in trades)
    out = {**perf, "vol": float(r.std() * math.sqrt(252)),
           "calmar": perf["cagr"] / abs(perf["max_drawdown"]) if perf.get("max_drawdown") else None,
           "trades": len(trades), "turnover": traded / float(eq.mean()) / years / 2,  # one-way, per year
           "crises": {}, "years": {}, "periods": {}}
    for name, a, b in CRISES:
        seg = _segment(eq, a, b)
        out["crises"][name] = float(seg.iloc[-1] / seg.iloc[0] - 1) if len(seg) > 1 else None
    for y in STUDY_YEARS:
        cur, prev = eq[eq.index.year == y], eq[eq.index.year < y]
        base = prev.iloc[-1] if len(prev) else (cur.iloc[0] if len(cur) else None)
        out["years"][str(y)] = float(cur.iloc[-1] / base - 1) if len(cur) and base else None
    for name, a, b in PERIODS:
        seg = _segment(eq, a, b)
        p = performance(seg) if len(seg) > 2 else {}
        out["periods"][name] = {"cagr": p.get("cagr"), "max_drawdown": p.get("max_drawdown")}
    return out


def _ic_summary(score: pd.DataFrame, fwd: pd.DataFrame) -> dict:
    ic = rank_ic(score, fwd).dropna()
    if ic.empty:
        return {"mean": None, "t": None}
    monthly = ic.iloc[::IC_HORIZON]  # non-overlapping samples for the t-statistic
    t = float(monthly.mean() / monthly.std() * math.sqrt(len(monthly))) if monthly.std() > 0 else None
    out = {"mean": float(ic.mean()), "t": t, "hit": float((ic > 0).mean())}
    for name, a, b in PERIODS:
        seg = _segment(ic, a, b)
        out[name] = float(seg.mean()) if len(seg) else None
    return out


def study(settings, start: str = "2006-01-03", single_k: int = 50) -> dict:
    """Every blend and book size, without and with the downtrend defense, plus single factors and the
    benchmarks, over ``start`` → the last stored session with the strategy's costs (commission, slippage,
    the won/dollar spread once, dividends after withholding tax)."""
    from . import defense, rules, strategy
    from .model import backtest
    from .store import Store

    store = Store(settings.paths.db)
    stocks = list(settings.history_tickers)
    etfs = [t for t in ("SPY", "RSP") if t not in stocks]
    panel = rules.price_panel(store, list(dict.fromkeys(stocks + etfs)))
    opens, closes = panel.opens, panel.closes
    cols = [t for t in stocks if t in closes.columns]
    window = closes.index[closes.index >= pd.Timestamp(start)]
    base = strategy.Params.from_cfg(settings.cfg)
    dc = {**defense.defense_cfg(settings), "enabled": True}
    expo = defense.session_multipliers(defense.benchmark_close(store, dc), window, dc)

    def run(scores: pd.DataFrame, port: dict, defended: bool) -> dict:
        p = copy.copy(base)
        for k, v in port.items():
            setattr(p, k, type(getattr(p, k))(v))
        p.fractional = True
        eq, trades = backtest(scores.reindex(window), opens, closes, p, expo if defended else None)
        return _book_metrics(eq["equity"], trades)

    prep = prepare(panel, cols, closes.index, settings.membership)
    members = prep.members if prep.members is not None else pd.DataFrame(True, index=closes.index, columns=cols)
    held = closes.loc[window, cols].notna() & members.loc[window, cols]
    hold_all = {"max_positions": 0, "entry_threshold": -strategy.NO_LIMIT, "exit_threshold": -strategy.NO_LIMIT,
                "max_hold_days": int(strategy.NO_LIMIT), "rank_exit": 0, "rebalance_band": 0.5}  # every member
    one = {**hold_all, "max_positions": 1}
    books: list[dict] = []

    def add(name: str, kind: str, scores: pd.DataFrame, port: dict, defended_too: bool = True) -> None:
        LOG.info("study: %s", name)
        row = {"name": name, "kind": kind, "plain": run(scores, port, False)}
        if defended_too:
            row["defended"] = run(scores, port, True)
        books.append(row)

    for t, label in (("SPY", "SPY 보유"), ("RSP", "RSP 보유 (현 챔피언 균등보유의 실제 보유 수단)")):
        if t in closes.columns:
            add(label, "benchmark", pd.DataFrame({t: 0.0}, index=window), one)
    add("균등보유 · 그날 편입 종목 전부 (연구 기준선)", "benchmark", held.astype(float).where(held) * 0.0, hold_all)
    ics: dict[str, dict] = {}
    fwd = prep.fwd
    for blend in BLENDS:
        spec = {"rule": "multifactor", "blend": blend, "universe": "stock"}
        scores = rules.member_scores(rules.rule_scores(spec, panel, cols, closes.index, membership=settings.membership),
                                     settings.membership)
        ics[f"복합: {BLENDS[blend]['short']}"] = _ic_summary(scores.loc[window], fwd.loc[window])
        for port in rules.rule_portfolios(spec):
            add(rules.describe_rule(spec, port), f"multifactor:{blend}", scores, port)
    single_port = {"max_positions": single_k, "entry_threshold": -strategy.NO_LIMIT,
                   "exit_threshold": -strategy.NO_LIMIT, "max_hold_days": int(strategy.NO_LIMIT),
                   "rank_exit": int(single_k * 1.6), "rebalance_band": 0.5}
    for f in FACTORS:
        score = prep.chars[f.id]
        ics[f.label] = _ic_summary(score.loc[window], fwd.loc[window])
        add(f"단일 팩터: {f.label} 상위 {single_k}", "single", monthly(score, prep.inside), single_port,
            defended_too=False)
    for g, s in prep.groups.items():
        ics[f"스타일: {GROUPS[g]}"] = _ic_summary(s.loc[window], fwd.loc[window])
    # dividend strategies (the yield tilt and the timing rules) on the same footing, without the defense
    for spec in ({"rule": "div_yield", "universe": "stock"},
                 *({"rule": "div_capture", "lead": lead, "post": post, "universe": "stock"}
                   for lead, post in ((1, 0), (2, 0), (5, 0), (5, 5))),
                 {"rule": "div_runup", "lead": rules.RUNUP_LEAD, "universe": "stock"},
                 {"rule": "div_month", "universe": "stock"}):
        scores = rules.member_scores(rules.rule_scores(spec, panel, cols, closes.index), settings.membership)
        ports = rules.rule_portfolios(spec)
        for port in (ports[2:] if spec["rule"] == "div_yield" else ports[1:2] if spec["rule"] == "div_capture" else ports):
            add(rules.describe_rule(spec, port), f"dividend:{spec['rule']}", scores, port, defended_too=False)
    sample = window[::IC_HORIZON]
    gcorr = {}
    keys = list(prep.groups)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            x, y = prep.groups[a].loc[sample], prep.groups[b].loc[sample]
            c = x.corrwith(y, axis=1).dropna()
            gcorr[f"{a}~{b}"] = float(c.mean()) if len(c) else None
    n_members = (closes.loc[window, cols].notna() & members.loc[window, cols]).sum(axis=1)
    return {"start": str(window[0].date()), "end": str(window[-1].date()), "books": books, "ic": ics,
            "group_corr": gcorr, "members_first": int(n_members.iloc[0]), "members_last": int(n_members.iloc[-1]),
            "costs": {"commission": base.commission, "slippage_bps": base.slippage_bps, "fx_fee": base.fx_fee,
                      "fx_mode": base.fx_mode, "dividend_tax": float(settings.cfg.get("universe", {}).get("dividend_tax", 0.15))},
            "defense": {k: dc.get(k) for k in ("benchmark", "sma_days", "risk_off_exposure", "vol_target")},
            "catalog": catalog()}


def render_study(res: dict) -> str:
    pct = lambda v: "-" if v is None else f"{v:+.1%}"  # noqa: E731
    num = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    c = res["costs"]
    lines = [
        f"# 멀티팩터 백테스트 ({res['start']} ~ {res['end']})", "",
        f"- 비용: 수수료 {c['commission']:.2%}(매수·매도 각각), 슬리피지 {c['slippage_bps']:.0f}bp, 환전 스프레드 "
        f"{c['fx_fee']:.2%} ({'입금·회수 때 한 번씩' if c['fx_mode'] == 'once' else '매매마다'}), "
        f"배당은 원천징수 {c['dividend_tax']:.0%} 뒤 재투자. 양도소득세는 미반영.",
        "- 신호는 전날 종가까지의 데이터로 만들고 다음 날 시가에 체결합니다. 종목 비교는 그날 S&P 500 편입 종목끼리만 합니다.",
        f"- 편입 종목 수: 시작일 {res['members_first']}개 → 마지막 {res['members_last']}개. "
        "universe/sp500.csv는 지금의 구성종목 + 최근 제외 종목만 담고 있어, 과거에 지수에서 빠진 종목(파산·피인수 등)은 "
        "빠져 있습니다 → 종목 기반 전략과 균등보유는 실제보다 좋아 보입니다(생존 편향). RSP·SPY는 실제 ETF라 이 편향이 없습니다.",
        "- 팩터는 1년(일부 3~5년) 이력이 쌓여야 계산되므로 시작일은 데이터 시작(2005-01) 1년 뒤입니다. 저베타는 2008년, "
        "장기 반전은 2010년부터 채워지고, 그전에는 같은 스타일의 다른 팩터만 씁니다.", "",
        "## 팩터와 근거 문헌", "", "| 팩터 | 스타일 | 정의 | 근거 문헌 |", "|---|---|---|---|",
    ]
    cat = res["catalog"]
    for f in cat["factors"].values():
        lines.append(f"| {f['label']} | {cat['groups'][f['group']]} | {f['definition']} | {f['reference']} |")
    lines += ["", "## 예측력: 다음 21거래일 수익률과의 순위상관(IC)", "",
              "| 점수 | IC 평균 | t값(월별 비중복) | IC>0 비율 | 2006~2015 | 2016~현재 |", "|---|---|---|---|---|---|"]
    for name, v in res["ic"].items():
        lines.append(f"| {name} | {num(v.get('mean'), 4)} | {num(v.get('t'))} | {pct(v.get('hit')).lstrip('+')} | "
                     f"{num(v.get('2006~2015'), 4)} | {num(v.get('2016~현재'), 4)} |")
    if res.get("group_corr"):
        lines += ["", "스타일 간 평균 순위상관: " + ", ".join(
            f"{'·'.join(cat['groups'][g] for g in k.split('~'))} {num(v)}" for k, v in res["group_corr"].items()), ""]
    for mode, title in (("plain", "하락장 방어 없이"), ("defended", "하락장 방어 적용 (실계좌와 같은 200일선·변동성 규칙)")):
        rows = [b for b in res["books"] if mode in b]
        lines += ["", f"## 전략 비교 — {title}", "",
                  "| 전략 | 연수익률 | 최대낙폭 | 샤프 | 변동성 | 2008 | 2020 | 2022 | 2006~2015 연 | 2016~ 연 | 연 회전율 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for b in rows:
            m = b[mode]
            lines.append(f"| {b['name']} | {pct(m['cagr'])} | {pct(m['max_drawdown'])} | {num(m['sharpe'])} | "
                         f"{pct(m['vol']).lstrip('+')} | {pct(m['years'].get('2008'))} | {pct(m['years'].get('2020'))} | "
                         f"{pct(m['years'].get('2022'))} | {pct(m['periods']['2006~2015']['cagr'])} | "
                         f"{pct(m['periods']['2016~현재']['cagr'])} | {m['turnover']:.0%} |")
        crisis_names = list(rows[0][mode]["crises"]) if rows else []
        lines += ["", "| 하락 구간 (SPY 고점→저점) | " + " | ".join(b["name"] for b in rows) + " |",
                  "|---|" + "---|" * len(rows)]
        for cn in crisis_names:
            lines.append(f"| {cn} | " + " | ".join(pct(b[mode]["crises"].get(cn)) for b in rows) + " |")
    lines += ["", "> 과거 성과는 미래 수익을 보장하지 않습니다. 실매매 전략은 주간 연구 토너먼트가 표본 밖 성과로 고릅니다.", ""]
    return "\n".join(lines)
