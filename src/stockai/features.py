"""Causal feature engineering on the trading calendar of the stock universe (US by default).

Decision time for trading day ``t`` is before that market's open (09:30 ET for US stocks, i.e. 23:30 KST,
22:30 KST in US daylight time). A value observed on date ``d`` with
availability lag ``L`` may be used only when ``d + L <= t`` (calendar days); every series is joined
with ``merge_asof`` on that availability date, so no feature can contain information from after the
decision time. Transforms are computed on each series' own calendar using trailing windows only.

Target: ``log(close[t+h-1] / open[t])`` on dividend/split-adjusted prices (enter at day-t open).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from .config import Settings
from .store import Store
from .universe import member_mask

# Key market/macro series attached to every stock row when [dataset] macro = "core" (the "core" feature set).
CORE_SERIES = ("SPX", "NASDAQ", "SOX", "RUSSELL", "VIX", "UST10Y", "UST13W", "DXY", "HYG", "TLT", "WTI", "GOLD",
               "COPPER", "BAA10Y", "HSI")
CORE_SUFFIXES = ("r5", "r20", "r60", "z250", "vol20", "d5", "d20", "lvl", "c5", "c20")


def is_core(col: str) -> bool:
    sid, _, suffix = col.partition("__")
    return sid in CORE_SERIES and suffix in CORE_SUFFIXES

FAMILY_BY_REGION = {
    "kr": "한국 시장", "asia": "아시아 증시", "europe": "유럽 증시", "us": "미국 증시·ETF",
    "commodity": "원자재", "fx": "환율", "crypto": "가상자산",
}


def family_of(meta: dict) -> str:
    if meta["source"] == "ecos":
        return "한국 금리·환율·물가"
    if meta["kind"] in ("monthly_index", "monthly_rate"):
        return "미국 실물경제"
    if meta["kind"] == "rate":
        return "금리·신용"
    if meta["kind"] == "level":
        return "변동성·심리"
    if meta["id"] in ("DXY", "USD_BROAD"):
        return "환율"
    if meta["id"] in ("HYG", "TLT"):
        return "금리·신용"
    return FAMILY_BY_REGION.get(meta["region"], "기타")


# ── Transforms (trailing windows only) ──────────────────────────────────────
def _z(x: pd.Series, window: int) -> pd.Series:
    mean = x.rolling(window, min_periods=window // 2).mean()
    std = x.rolling(window, min_periods=window // 2).std()
    return (x - mean) / std.replace(0, np.nan)


def series_transforms(values: pd.Series, kind: str, zwin: int = 250) -> pd.DataFrame:
    v = values.astype(float).dropna()
    v = v[~v.index.duplicated(keep="last")].sort_index()
    out = {}
    if kind == "price":
        lp = np.log(v.where(v > 0))
        r1 = lp.diff()
        out = {
            "r1": r1, "r5": lp.diff(5), "r20": lp.diff(20), "r60": lp.diff(60),
            "z250": _z(lp, zwin), "vol20": r1.rolling(20, min_periods=15).std() * np.sqrt(252),
        }
    elif kind == "rate":
        out = {"lvl": v, "d1": v.diff(), "d5": v.diff(5), "d20": v.diff(20), "z250": _z(v, zwin)}
    elif kind == "level":
        lv = np.log(v.where(v > 0))
        out = {"lvl": v, "c1": lv.diff(), "c5": lv.diff(5), "c20": lv.diff(20), "z250": _z(v, zwin)}
    elif kind == "monthly_index":
        lv = np.log(v.where(v > 0))
        yoy = lv.diff(12)
        out = {"yoy": yoy, "mom": lv.diff(), "yoy_chg3": yoy.diff(3)}
    elif kind == "monthly_rate":
        out = {"lvl": v, "d1": v.diff(), "d3": v.diff(3), "d12": v.diff(12)}
    else:
        raise ValueError(f"unknown kind {kind}")
    return pd.DataFrame(out)


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def total_return_factor(close: pd.Series, net_dividend: pd.Series) -> pd.Series:
    """Back-adjustment factor that reinvests each (after-tax) dividend at the prior close:
    factor_t = prod over ex-dates E > t of (1 - D_E / close_{E-1})."""
    m = (1 - net_dividend.fillna(0.0) / close.shift(1)).where(lambda x: np.isfinite(x) & (x > 0) & (x <= 1), 1.0)
    return m[::-1].cumprod()[::-1] / m


def adjusted_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Scale OHLC so returns include dividends: by our own after-tax factor when the dividend history is
    stored (``net_dividend`` column from ``read_stock``), else by Yahoo's adj_close/close."""
    if "net_dividend" in df:
        factor = total_return_factor(df["close"], df["net_dividend"])
    else:
        factor = (df["adj_close"] / df["close"]).where(lambda x: np.isfinite(x) & (x > 0), 1.0)
    out = pd.DataFrame(index=df.index)
    for col in ("open", "high", "low", "close"):
        out[col] = df[col] * factor
    out["volume"] = df["volume"]
    # Yahoo sometimes reports open=0 on thin days; fall back to previous adjusted close.
    bad = ~(out["open"] > 0)
    out.loc[bad, "open"] = out["close"].shift(1)[bad]
    return out


def stock_features(df: pd.DataFrame, bench_close: pd.Series | None) -> pd.DataFrame:
    a = adjusted_ohlc(df)
    lp = np.log(a["close"])
    r1 = lp.diff()
    lv = np.log1p(a["volume"].clip(lower=0))
    out = pd.DataFrame(index=a.index)
    for n in (1, 5, 20, 60, 120):
        out[f"own__r{n}"] = lp.diff(n)
    out["own__vol20"] = r1.rolling(20, min_periods=15).std() * np.sqrt(252)
    out["own__vol60"] = r1.rolling(60, min_periods=40).std() * np.sqrt(252)
    out["own__rsi14"] = rsi(a["close"])
    for n in (20, 60, 120):
        out[f"own__dev_ma{n}"] = lp - np.log(a["close"].rolling(n, min_periods=int(n * 0.8)).mean())
    out["own__dd252"] = lp - np.log(a["close"].rolling(252, min_periods=60).max())
    out["own__volz20"] = (lv - lv.rolling(60, min_periods=40).mean()) / lv.rolling(60, min_periods=40).std()
    out["own__range20"] = np.log(a["high"] / a["low"]).rolling(20, min_periods=15).mean()
    out["own__gap1"] = np.log(a["open"] / a["close"].shift(1))
    out["own__maxret20"] = r1.rolling(20, min_periods=15).max()
    # Price anomalies from the empirical asset-pricing literature (trailing windows only):
    out["own__mom12_1"] = lp.shift(21) - lp.shift(252)  # 12-1 month momentum (Jegadeesh & Titman 1993)
    out["own__rmom60"] = out["own__r60"] / (out["own__vol60"] * np.sqrt(60 / 252)).replace(0, np.nan)  # risk-adjusted
    up, down = (r1 > 0).astype(float).where(r1.notna()), (r1 < 0).astype(float).where(r1.notna())
    out["own__id60"] = np.sign(out["own__r60"]) * (down.rolling(60, min_periods=40).mean()
                                                  - up.rolling(60, min_periods=40).mean())  # frog-in-the-pan (Da et al. 2014)
    out["own__skew60"] = r1.rolling(60, min_periods=40).skew()  # lottery demand (Bali et al. 2011)
    if bench_close is not None:
        kl = np.log(bench_close.reindex(a.index).ffill())
        out["own__rel20"] = out["own__r20"] - kl.diff(20)
        out["own__rel60"] = out["own__r60"] - kl.diff(60)
        kr = kl.diff()
        cov = r1.rolling(120, min_periods=60).cov(kr)
        out["own__beta120"] = cov / kr.rolling(120, min_periods=60).var()
        resid = r1 - out["own__beta120"].shift(1) * kr  # market-residual daily return
        out["own__ivol60"] = resid.rolling(60, min_periods=40).std() * np.sqrt(252)  # idiosyncratic vol (Ang et al. 2006)
        lagged = resid.shift(21)  # residual momentum, 12-1 months, per unit of residual risk (Blitz et al. 2011)
        out["own__resmom"] = lagged.rolling(231, min_periods=150).sum() / (
            lagged.rolling(231, min_periods=150).std() * np.sqrt(231)).replace(0, np.nan)
    return out


def stock_targets(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    a = adjusted_ohlc(df)
    out = pd.DataFrame(index=a.index)
    lo = np.log(a["open"])
    lc = np.log(a["close"])
    for h in horizons:
        out[f"y{h}"] = lc.shift(-(h - 1)) - lo
    return out


# ── Availability-aligned joins ──────────────────────────────────────────────
def align_asof(decision_dates: pd.DatetimeIndex, frame: pd.DataFrame, lag_days: int) -> pd.DataFrame:
    """For each decision date t take the latest row whose (date + lag) <= t."""
    if frame.empty:
        return pd.DataFrame(index=decision_dates, columns=frame.columns, dtype=float)
    right = frame.copy()
    right["_avail"] = right.index + pd.Timedelta(days=lag_days)
    right["_obs_date"] = right.index
    right = right.sort_values("_avail").reset_index(drop=True)
    left = pd.DataFrame({"_t": decision_dates}).sort_values("_t")
    merged = pd.merge_asof(left, right, left_on="_t", right_on="_avail", direction="backward")
    merged.index = pd.DatetimeIndex(merged.pop("_t"))
    merged = merged.drop(columns=["_avail"])
    return merged


def load_values(store: Store, meta: dict) -> pd.Series:
    if meta["source"] == "yahoo":
        df = store.read_ohlcv(meta["id"])
        if df.empty:
            return pd.Series(dtype=float)
        col = "close" if meta["kind"] in ("rate", "level") else "adj_close"
        s = df[col].where(df[col].notna(), df["close"])
        return s.dropna()
    return store.read_series(meta["id"])


def read_stock(store: Store, ticker: str) -> pd.DataFrame:
    """Stock bars without Yahoo's zero-volume placeholder rows (exchange holidays, suspensions)."""
    raw = store.read_ohlcv(ticker)
    if raw.empty:
        return raw
    raw = raw[raw["volume"].fillna(0) > 0]
    div = store.read_dividends(ticker)
    if div is not None and len(raw):
        # Credit each dividend on the first stored session on/after its ex-date, net of withholding tax.
        pos = raw.index.searchsorted(div.index)
        ok = pos < len(raw)
        net = pd.Series(div.to_numpy()[ok] * (1 - Store.dividend_tax), index=raw.index[pos[ok]])
        raw = raw.assign(net_dividend=net.groupby(level=0).sum().reindex(raw.index).fillna(0.0))
    return raw


def trading_calendar(store: Store, tickers: list[str], benchmark: str = "SPX",
                     frames: dict[str, pd.DataFrame] | None = None) -> pd.DatetimeIndex:
    """Exchange sessions: benchmark index dates plus dates on which at least half of the universe traded
    (Yahoo's index feed is sometimes a day behind the stock feed). ``frames``: already loaded stock bars."""
    k = store.read_ohlcv(benchmark)
    if k.empty:
        dates = set()
    else:
        traded = k["volume"].fillna(0) > 0  # drops Yahoo's zero-volume holiday placeholders
        dates = set(k.index[traded if traded.mean() > 0.5 else k["close"].notna()])
    indexes = [(frames[t] if frames is not None and t in frames else read_stock(store, t)).index for t in tickers]
    indexes = [ix for ix in indexes if len(ix)]
    if indexes:
        counts = pd.Series(np.concatenate([ix.to_numpy() for ix in indexes])).value_counts()
        live = max(1, len(indexes) // 2)
        dates |= set(pd.DatetimeIndex(counts.index[counts.to_numpy() >= live]))
    return pd.DatetimeIndex(sorted(dates))


def next_business_day(d: date) -> date:
    nxt = pd.Timestamp(d) + pd.offsets.BDay(1)
    return nxt.date()


@dataclass
class Dataset:
    frame: pd.DataFrame
    feature_cols: list[str]
    target_cols: list[str]
    families: dict[str, str] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def macro_block(settings: Settings, store: Store, decision_dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    zwin = int(settings.cfg.get("dataset", {}).get("zscore_window", 250))
    core_only = str(settings.cfg.get("dataset", {}).get("macro", "all")) == "core"
    blocks, families = [], {}
    for sid, meta in settings.registry().items():
        if meta["group"] == "stock" or (core_only and sid not in CORE_SERIES):
            continue
        values = load_values(store, meta)
        if len(values) < 30:
            continue
        tf = series_transforms(values, meta["kind"], zwin)
        tf.columns = [f"{sid}__{c}" for c in tf.columns]
        if core_only:
            tf = tf[[c for c in tf.columns if is_core(c)]]
        aligned = align_asof(decision_dates, tf, meta["lag"]).drop(columns=["_obs_date"])
        blocks.append(aligned)
        for c in tf.columns:
            families[c] = family_of(meta)
    frame = pd.concat(blocks, axis=1) if blocks else pd.DataFrame(index=decision_dates)
    return frame, families


def build_dataset(settings: Settings, decision_date: date | None = None, store: Store | None = None,
                  tickers: list[str] | None = None, rows_from: date | None = None) -> Dataset:
    """One row per stock and session while the stock was an index member (``settings.membership``), plus the
    decision date for current members. ``rows_from`` keeps only rows on/after that date (features still use the
    full history), which is all the daily signal needs."""
    store = store or Store(settings.paths.db)
    ds_cfg = settings.cfg.get("dataset", {})
    horizons = [int(h) for h in ds_cfg.get("horizons", [1, 5, 20])]
    min_hist = int(ds_cfg.get("min_history_days", 130))
    tickers = tickers or settings.history_tickers
    current = set(settings.tickers)
    members = settings.membership
    raws = {t: read_stock(store, t) for t in tickers}
    cal = trading_calendar(store, tickers, settings.benchmark, raws)
    if len(cal) == 0:
        raise RuntimeError("시세 데이터가 없습니다. 먼저 `stockai collect`를 실행하세요.")
    if decision_date is not None:
        cal = cal.union(pd.DatetimeIndex([pd.Timestamp(decision_date)]))
    macro, families = macro_block(settings, store, cal)
    bench = store.read_ohlcv(settings.benchmark)
    bench_close = bench["close"] if not bench.empty else None
    k_targets = stock_targets(bench.assign(adj_close=bench["close"]), horizons) if not bench.empty else None

    if rows_from is not None:
        cal_rows = cal[cal >= pd.Timestamp(rows_from)]
        macro = macro.loc[cal_rows]
    parts = []
    for ticker in tickers:
        raw = raws.pop(ticker)
        if len(raw) < min_hist + 20:
            continue
        own = stock_features(raw, bench_close)
        own_aligned = align_asof(cal, own, 1)
        stale = (own_aligned.index - pd.DatetimeIndex(own_aligned.pop("_obs_date"))).days
        own_aligned["own__stale_days"] = stale
        tgt = stock_targets(raw, horizons)
        # Rows: days the stock traded (after warm-up) plus the requested decision date.
        first_ok = raw.index[min(min_hist, len(raw) - 1)]
        rows = raw.index[raw.index >= first_ok]
        if ticker in members:  # only while it was in the index (no look-ahead from today's member list)
            rows = rows[member_mask(members[ticker], rows).to_numpy()]
        if decision_date is not None and ticker in current:
            rows = rows.union(pd.DatetimeIndex([pd.Timestamp(decision_date)]))
        rows = rows[rows.isin(cal)]
        if rows_from is not None:
            rows = rows[rows >= pd.Timestamp(rows_from)]
        if not len(rows):
            continue
        tg = tgt.reindex(rows)
        extra = {"date": rows, "ticker": ticker, "dow": rows.day_of_week, "month": rows.month}
        if k_targets is not None:
            for h in horizons:
                extra[f"x{h}"] = tg[f"y{h}"].to_numpy() - k_targets[f"y{h}"].reindex(rows).to_numpy()
        head = pd.DataFrame(extra, index=rows)
        part = pd.concat([head, own_aligned.loc[rows], macro.loc[rows], tg], axis=1)
        parts.append(part.reset_index(drop=True))
    if not parts:
        raise RuntimeError("학습 가능한 종목이 없습니다 (이력이 너무 짧음).")
    frame = pd.concat(parts, ignore_index=True)
    del parts
    target_cols = [c for c in frame.columns if c[:1] in ("y", "x") and c[1:].isdigit()]
    frame[target_cols] = frame[target_cols].astype("float32")
    feature_cols = [c for c in frame.columns if c not in ("date", "ticker", *target_cols)]
    # Drop features that are almost always missing (e.g. a series that failed to download).
    coverage = frame[feature_cols].notna().mean()
    feature_cols = [c for c in feature_cols if coverage[c] >= 0.3]
    frame[feature_cols] = frame[feature_cols].astype("float32")
    for c in feature_cols:
        if c.startswith("own__") or c in ("dow", "month"):
            families[c] = "종목 자체 지표" if c.startswith("own__") else "달력"
    frame = frame.sort_values(["date", "ticker"]).reset_index(drop=True)
    return Dataset(
        frame=frame,
        feature_cols=feature_cols,
        target_cols=target_cols,
        families={c: families.get(c, "기타") for c in feature_cols},
        meta={"horizons": horizons, "target_horizon": int(ds_cfg.get("target_horizon", 5)),
              "built_through": str(cal.max().date())},
    )


def save_dataset(settings: Settings, ds: Dataset):
    path = settings.paths.data / "dataset.pkl"
    with path.open("wb") as fh:
        pickle.dump(ds, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_dataset(settings: Settings) -> Dataset:
    with (settings.paths.data / "dataset.pkl").open("rb") as fh:
        return pickle.load(fh)
