"""Incremental download of every configured series into SQLite.

Re-running is cheap: each series restarts ``refetch_days`` before its last stored date so revised or
incomplete (intraday) bars are overwritten. A failing series is logged and skipped.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta, timezone

import pandas as pd
import requests

from . import sources
from .config import Settings
from .store import Store

LOG = logging.getLogger(__name__)
Progress = Callable[[str, float], None]
KST = timezone(timedelta(hours=9))
# Hours after 00:00 KST of a bar's date when that daily bar is final (session closed + buffer).
# Ids whose meaning changed: the stored bars came from this older symbol (the Dow Jones index used the id
# "DOW", which is now Dow Inc., an S&P 500 member). Bars of a key whose symbol changed are dropped and refetched.
LEGACY_SYMBOLS = {"DOW": "^DJI"}
SESSION_FINAL_HOURS = {"kr": 16.0, "asia": 17.5, "europe": 26.0, "us": 30.5, "commodity": 31.5, "fx": 33.0,
                       "crypto": 33.0}


def first_incomplete_date(region: str, now: datetime | None = None) -> date:
    """Earliest bar date that may still be forming at ``now``; bars on/after it are not stored."""
    now_kst = (now or datetime.now(UTC)).astimezone(KST).replace(tzinfo=None)
    hours = SESSION_FINAL_HOURS.get(region, 33.0)
    d = now_kst.date() - timedelta(days=3)
    while datetime.combine(d, datetime.min.time()) + timedelta(hours=hours) <= now_kst:
        d += timedelta(days=1)
    return d


def _start_for(store: Store, key: str, table: str, default: str, refetch: int) -> str:
    last = store.last_date(key, table)
    if not last:
        return default
    return (date.fromisoformat(last) - timedelta(days=refetch)).isoformat()


def collect(settings: Settings, only: set[str] | None = None, progress: Progress | None = None) -> dict:
    cfg = settings.cfg["data"]
    store = Store(settings.paths.db)
    refetch = int(cfg.get("refetch_days", 10))
    default_start = cfg.get("start", "2005-01-01")
    registry = settings.registry()
    if only:
        registry = {k: v for k, v in registry.items() if k in only}
    report = {"ok": [], "failed": {}, "skipped": []}
    total = max(len(registry), 1)
    done = 0

    def tick(msg: str) -> None:
        if progress:
            progress(msg, min(done / total, 1.0))

    # Yahoo: group symbols by start date so one batch call covers many symbols. Tradeable symbols whose
    # dividend/split history is not stored yet are fetched from the start once (total-return prices need it).
    yahoo = {k: v for k, v in registry.items() if v["source"] == "yahoo"}
    for key, meta in yahoo.items():
        before = store.symbol_of(key)
        if before is None and store.last_date(key):
            before = LEGACY_SYMBOLS.get(key, meta["symbol"])
        if before is not None and before != meta["symbol"]:
            LOG.info("%s now means %s (was %s): dropping stored bars", key, meta["symbol"], before)
            store.delete_ticker(key)
        store.set_symbol(key, meta["symbol"])
    tradeable = set(settings.tradeables)
    total += len([k for k in yahoo if k in tradeable and not store.has_actions(k)])

    def fetch(keys_by_start: dict[str, list[str]]) -> set[str]:
        nonlocal done
        redo: set[str] = set()
        for start, keys in sorted(keys_by_start.items()):
            full = start == default_start
            for i in range(0, len(keys), 25):
                chunk = keys[i : i + 25]
                symbols = [yahoo[k]["symbol"] for k in chunk]
                tick(f"Yahoo {len(symbols)}개 ({start}~)")
                frames = sources.yahoo_download(symbols, start)
                for key in chunk:
                    sym = yahoo[key]["symbol"]
                    df = frames.get(sym)
                    done += 1
                    if df is None or df.empty:
                        store.log_fetch(key, "yahoo", error="no data returned")
                        report["failed"][key] = "no data returned"
                        continue
                    splits = df["stock_splits"].fillna(0) if "stock_splits" in df else pd.Series(dtype=float)
                    if not full and (~splits.isin([0.0, 1.0])).any():
                        # Yahoo re-bases the whole history on a split: refetch it all so every bar shares one basis.
                        redo.add(key)
                        continue
                    cutoff = first_incomplete_date(yahoo[key]["region"])
                    df = df[df.index < pd.Timestamp(cutoff)]
                    store.delete_ohlcv_from(key, cutoff.isoformat())
                    n = store.upsert_ohlcv(key, df)
                    acts = store.upsert_actions(key, df)
                    store.log_fetch(key, "yahoo", rows=n)
                    if full:
                        store.log_fetch(f"actions:{key}", "yahoo", rows=acts)
                    report["ok"].append(key)
                tick(f"Yahoo 저장 {done}/{total}")
                time.sleep(0.5)  # ~500 stocks: be gentle with Yahoo's rate limit
        return redo

    batches: dict[str, list[str]] = {}
    for key in yahoo:
        start = _start_for(store, key, "ohlcv", default_start, refetch)
        if key in tradeable and not store.has_actions(key):
            start = default_start
        batches.setdefault(start, []).append(key)
    redo = fetch(batches)
    if redo:
        LOG.info("stock split detected, refetching full history: %s", sorted(redo))
        total += len(redo)
        fetch({default_start: sorted(redo)})

    session = requests.Session()
    for key, meta in registry.items():
        if meta["source"] != "fred":
            continue
        start = _start_for(store, key, "series", default_start, refetch)
        tick(f"FRED {meta['symbol']}")
        try:
            s = sources.fred_series(meta["symbol"], start, session)
            n = store.upsert_series(key, s)
            store.log_fetch(key, "fred", rows=n)
            report["ok"].append(key)
        except Exception as exc:
            LOG.warning("FRED %s failed: %s", key, exc)
            store.log_fetch(key, "fred", error=f"{type(exc).__name__}: {exc}")
            report["failed"][key] = str(exc)[:200]
        done += 1

    ecos_items = {k: v for k, v in registry.items() if v["source"] == "ecos"}
    key_value = sources.ecos_key()
    for key, meta in ecos_items.items():
        done += 1
        if not key_value:
            report["skipped"].append(key)
            continue
        start = _start_for(store, key, "series", default_start, refetch)
        tick(f"ECOS {meta['label']}")
        try:
            s = sources.ecos_series(meta["stat"], meta["cycle"], meta["item"], start, key_value, session)
            n = store.upsert_series(key, s)
            store.log_fetch(key, "ecos", rows=n)
            report["ok"].append(key)
        except Exception as exc:
            LOG.warning("ECOS %s failed: %s", key, exc)
            store.log_fetch(key, "ecos", error=f"{type(exc).__name__}: {exc}")
            report["failed"][key] = str(exc)[:200]
    if progress:
        progress("완료", 1.0)
    return report
