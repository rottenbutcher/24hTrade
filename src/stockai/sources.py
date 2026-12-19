"""Free data sources: Yahoo Finance (yfinance), FRED public CSV, Bank of Korea ECOS.

Each function returns clean pandas objects indexed by exchange-local date and raises on failure;
the collector records failures per series and carries on.
"""

from __future__ import annotations

import csv
import io
import logging
import math
import os
import time
from datetime import date, datetime

import pandas as pd
import requests

LOG = logging.getLogger(__name__)
USER_AGENT = "stockai/0.1 (personal research)"


# ── Yahoo Finance ────────────────────────────────────────────────────────────
def _normalize_yahoo(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    df = frame.copy()
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    if "adj_close" not in df.columns and "close" in df.columns:
        df["adj_close"] = df["close"]
    needed = ["open", "high", "low", "close", "adj_close", "volume"]
    for col in needed:
        if col not in df.columns:
            df[col] = float("nan")
    extra = [c for c in ("dividends", "stock_splits") if c in df.columns]
    df = df[needed + extra].apply(pd.to_numeric, errors="coerce")
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    return df


def yahoo_download(symbols: list[str], start: str, retries: int = 3, pause: float = 2.0) -> dict[str, pd.DataFrame]:
    """Daily OHLCV (split-adjusted OHLC + dividend-adjusted ``adj_close``) plus ``dividends`` and
    ``stock_splits`` columns for several symbols."""
    import yfinance as yf

    out: dict[str, pd.DataFrame] = {}
    pending = list(symbols)
    for attempt in range(retries):
        if not pending:
            break
        try:
            raw = yf.download(
                pending, start=start, auto_adjust=False, actions=True, group_by="ticker",
                threads=True, progress=False, timeout=30,
            )
        except Exception as exc:  # network / rate limit
            LOG.warning("yahoo batch failed (%s): %s", attempt + 1, exc)
            time.sleep(pause * (attempt + 1))
            continue
        still = []
        for sym in pending:
            try:
                frame = raw[sym] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                still.append(sym)
                continue
            df = _normalize_yahoo(frame)
            if df.empty:
                still.append(sym)
            else:
                out[sym] = df
        pending = still
        if pending:
            time.sleep(pause * (attempt + 1))
    return out


def yahoo_upcoming_dividends(symbols: list[str]) -> dict[str, str]:
    """Next announced ex-dividend date (ISO) per symbol, from Yahoo's calendar; missing when none is known."""
    import yfinance as yf

    out: dict[str, str] = {}
    for sym in symbols:
        try:
            cal = yf.Ticker(sym).calendar or {}
            ex = cal.get("Ex-Dividend Date") if isinstance(cal, dict) else None
            if ex is not None:
                out[sym] = pd.Timestamp(ex).date().isoformat()
        except Exception as exc:  # one bad symbol must not stop the rest
            LOG.debug("calendar %s failed: %s", sym, exc)
    return out


# ── FRED (no key) ────────────────────────────────────────────────────────────
def parse_fred_csv(text: str) -> pd.Series:
    rows = list(csv.reader(io.StringIO(text.lstrip("﻿"))))
    if not rows or len(rows[0]) < 2:
        raise ValueError("unexpected FRED CSV")
    dates, values = [], []
    for row in rows[1:]:
        if len(row) < 2 or not row[1] or row[1] == ".":
            continue
        try:
            v = float(row[1])
            d = datetime.fromisoformat(row[0]).date()
        except ValueError:
            continue
        if math.isfinite(v):
            dates.append(d)
            values.append(v)
    if not values:
        raise ValueError("no observations")
    return pd.Series(values, index=pd.to_datetime(dates), dtype=float)


def _fred_get(url: str, timeout: float) -> str:
    """FRED's CDN stalls plain Python TLS clients; curl_cffi (installed with yfinance) is accepted."""
    try:
        from curl_cffi import requests as cffi

        r = cffi.get(url, timeout=timeout, impersonate="chrome")
        r.raise_for_status()
        return r.text
    except ImportError:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "curl/8.5.0"})
        r.raise_for_status()
        return r.text


def fred_series(series: str, start: str, session: requests.Session | None = None) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start}"
    for attempt in range(3):
        try:
            return parse_fred_csv(_fred_get(url, timeout=30))
        except Exception as exc:
            if attempt == 2:
                raise
            LOG.warning("FRED %s retry: %s", series, exc)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


# ── Bank of Korea ECOS (free key) ───────────────────────────────────────────
def ecos_key() -> str | None:
    key = os.environ.get("ECOS_API_KEY", "").strip()
    return key or None


def _ecos_period(cycle: str, d: date) -> str:
    if cycle == "D":
        return d.strftime("%Y%m%d")
    if cycle == "M":
        return d.strftime("%Y%m")
    if cycle == "Q":
        return f"{d.year}Q{(d.month - 1) // 3 + 1}"
    if cycle == "A":
        return str(d.year)
    raise ValueError(f"unsupported ECOS cycle {cycle}")


def _ecos_date(cycle: str, text: str) -> pd.Timestamp:
    if cycle == "D":
        return pd.Timestamp(datetime.strptime(text, "%Y%m%d"))
    if cycle == "M":
        return pd.Timestamp(datetime.strptime(text, "%Y%m"))
    if cycle == "Q":
        year, q = text.split("Q")
        return pd.Timestamp(int(year), (int(q) - 1) * 3 + 1, 1)
    return pd.Timestamp(int(text), 1, 1)


def ecos_series(stat: str, cycle: str, item: str, start: str, key: str,
                session: requests.Session | None = None, page: int = 10000) -> pd.Series:
    session = session or requests.Session()
    begin = _ecos_period(cycle, datetime.fromisoformat(start).date())
    end = _ecos_period(cycle, date.today())
    dates, values = [], []
    first = 1
    while True:
        url = (f"https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/{first}/{first + page - 1}/"
               f"{stat}/{cycle}/{begin}/{end}/{item}")
        r = session.get(url, timeout=40, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        payload = r.json()
        if "StatisticSearch" not in payload:
            result = payload.get("RESULT", {})
            if result.get("CODE") == "INFO-200":  # no data
                break
            raise ValueError(f"ECOS error {result.get('CODE')}: {result.get('MESSAGE')}")
        block = payload["StatisticSearch"]
        for row in block.get("row", []):
            try:
                v = float(str(row["DATA_VALUE"]).replace(",", ""))
            except (TypeError, ValueError):
                continue
            dates.append(_ecos_date(cycle, row["TIME"]))
            values.append(v)
        total = int(block.get("list_total_count", 0))
        first += page
        if first > total:
            break
    if not values:
        raise ValueError("no observations")
    s = pd.Series(values, index=pd.DatetimeIndex(dates), dtype=float)
    return s[~s.index.duplicated(keep="last")].sort_index()
