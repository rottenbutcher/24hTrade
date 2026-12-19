"""Stock universe file: S&P 500 constituents with point-in-time membership.

``universe/sp500.csv`` columns: ticker (Yahoo symbol), name, sector, added (YYYY-MM-DD; empty = member since
before the data starts), removed (empty = current member). Training rows exist only while a stock was a member
(added <= date < removed), which removes the look-ahead of using today's members for past dates.

What remains: stocks that left the index before this file was made are missing (Yahoo has no data for most of
them), so equal-weight results still look somewhat better than reality (survivorship bias).

``refresh`` (weekly, from Wikipedia's constituent table) appends new members and dates the removals, so from
now on the history of index changes is recorded as it happens.

``universe/extra.csv`` (same columns) holds US stocks and ETFs outside the S&P 500 that the user added
(``stockai universe-add PLTR`` or the app's search box). Their ``added`` date is the day they were added, so
they are scored and traded from then on but never enter past backtests: picking a stock because it already
went up would otherwise flatter every result (hindsight selection).
"""

from __future__ import annotations

import csv
import io
import logging
from datetime import date
from pathlib import Path

import pandas as pd
import requests

LOG = logging.getLogger(__name__)
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
FIELDS = ["ticker", "name", "sector", "added", "removed"]
SECTOR_KO = {
    "Information Technology": "정보기술", "Health Care": "헬스케어", "Financials": "금융",
    "Consumer Discretionary": "임의소비재", "Communication Services": "커뮤니케이션", "Industrials": "산업재",
    "Consumer Staples": "필수소비재", "Energy": "에너지", "Utilities": "유틸리티", "Real Estate": "부동산",
    "Materials": "소재",
}
MIN_MEMBERS, MAX_MEMBERS = 480, 520   # a parse that finds fewer/more is treated as broken
MAX_CHANGES = 30                       # more changes than this in one refresh is treated as broken
MAX_EXTRA = 100                        # user-added stocks: each one adds download and training time
US_LISTINGS = {"NMS", "NGM", "NCM", "NAS", "NYQ", "NYS", "ASE", "PCX", "BTS", "NYSEArca"}  # Yahoo exchange codes
YF_SECTOR_KO = {
    "Technology": "정보기술", "Healthcare": "헬스케어", "Financial Services": "금융", "Consumer Cyclical": "임의소비재",
    "Communication Services": "커뮤니케이션", "Industrials": "산업재", "Consumer Defensive": "필수소비재",
    "Energy": "에너지", "Utilities": "유틸리티", "Real Estate": "부동산", "Basic Materials": "소재",
}


def yahoo_symbol(symbol: str) -> str:
    """Wikipedia/S&P class-share notation (BRK.B) to Yahoo's (BRK-B)."""
    return str(symbol).strip().upper().replace(".", "-")


def read_file(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as fh:
        rows = [{k: (r.get(k) or "").strip() for k in FIELDS} for r in csv.DictReader(fh)]
    return [r for r in rows if r["ticker"]]


def write_file(path: Path, rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: (r["ticker"], r["added"]))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in FIELDS} for r in rows)


def parse_wikipedia(html: str) -> list[dict]:
    table = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})[0]
    out = []
    for rec in table.to_dict("records"):
        added = pd.to_datetime(rec.get("Date added"), errors="coerce")
        out.append({"ticker": yahoo_symbol(rec["Symbol"]), "name": str(rec["Security"]).strip(),
                    "sector": SECTOR_KO.get(str(rec["GICS Sector"]).strip(), "기타"),
                    "added": "" if pd.isna(added) else added.date().isoformat(), "removed": ""})
    return out


def fetch_sp500(timeout: float = 30) -> list[dict]:
    r = requests.get(WIKI_URL, timeout=timeout, headers={"User-Agent": "stockai/0.1 (personal research)"})
    r.raise_for_status()
    rows = parse_wikipedia(r.text)
    if not MIN_MEMBERS <= len(rows) <= MAX_MEMBERS:
        raise ValueError(f"unexpected number of S&P 500 members parsed: {len(rows)}")
    return rows


def refresh(path: Path, fetched: list[dict], today: date | None = None) -> dict:
    """Merge the current constituent list into the file: new members get a row (added = the listed date, or
    today when the listed date is older than our record), members no longer listed get removed = today.
    Names already in the file are kept (e.g. Korean names). Nothing is written when the change looks broken."""
    today_s = (today or date.today()).isoformat()
    rows = read_file(path) if Path(path).exists() else []
    active = {r["ticker"]: r for r in rows if not r["removed"]}
    listed = {r["ticker"]: r for r in fetched}
    added = [t for t in listed if t not in active]
    removed = [t for t in active if t not in listed]
    if rows and len(added) + len(removed) > MAX_CHANGES:
        raise ValueError(f"too many index changes at once ({len(added)} in, {len(removed)} out); not applied")
    for t in removed:
        active[t]["removed"] = today_s
    for t in added:
        rec = dict(listed[t])
        last_out = max((r["removed"] for r in rows if r["ticker"] == t and r["removed"]), default="")
        if rows and (not rec["added"] or rec["added"] <= last_out):  # unknown or stale date: count from today
            rec["added"] = today_s
        rows.append(rec)
    for t, r in active.items():  # keep sectors current (GICS reclassifications)
        if t in listed and listed[t]["sector"] != "기타":
            r["sector"] = listed[t]["sector"]
    write_file(path, rows)
    return {"members": len(listed), "added": sorted(added), "removed": sorted(removed)}


def lookup(symbol: str) -> dict:
    """Name and sector of a US-listed stock or ETF from Yahoo; ValueError when it is not one (OTC, foreign
    listing, crypto, unknown symbol)."""
    import yfinance as yf

    sym = yahoo_symbol(symbol)
    try:
        info = yf.Ticker(sym).info or {}
    except Exception as exc:
        raise ValueError(f"{sym}: Yahoo에서 찾지 못했습니다 ({type(exc).__name__})") from exc
    kind = info.get("quoteType")
    if kind not in ("EQUITY", "ETF"):
        raise ValueError(f"{sym}: 주식·ETF가 아닙니다 ({kind or '정보 없음'})")
    if info.get("currency") != "USD" or info.get("exchange") not in US_LISTINGS:
        raise ValueError(f"{sym}: 미국 거래소(나스닥·뉴욕) 상장 종목이 아닙니다 ({info.get('exchange')})")
    name = str(info.get("longName") or info.get("shortName") or sym).strip()
    sector = "ETF" if kind == "ETF" else YF_SECTOR_KO.get(info.get("sector") or "", "기타")
    return {"ticker": sym, "name": name, "sector": sector}


def add_extra(path: Path, index_rows: list[dict], symbols: list[str], today: str, find=None) -> dict:
    """Append US stocks to the extra file with added = today. Index members and active extras are skipped."""
    find = find or lookup
    rows = read_file(path) if Path(path).exists() else []
    in_index = {r["ticker"] for r in index_rows if not r["removed"]}
    active = {r["ticker"] for r in rows if not r["removed"]}
    added, skipped = [], {}
    for raw in symbols:
        t = yahoo_symbol(raw)
        if t in in_index:
            skipped[t] = "이미 S&P 500 종목입니다"
        elif t in active:
            skipped[t] = "이미 추가된 종목입니다"
        elif len(active) >= MAX_EXTRA:
            skipped[t] = f"추가 종목은 최대 {MAX_EXTRA}개입니다"
        else:
            try:
                info = find(t)
            except ValueError as exc:
                skipped[t] = str(exc)
                continue
            rows.append({**info, "added": today, "removed": ""})
            active.add(t)
            added.append(t)
    if added:
        write_file(path, rows)
    return {"added": added, "skipped": skipped, "extra": sorted(active)}


def remove_extra(path: Path, symbols: list[str], today: str) -> dict:
    """Date the removal (the strategies then sell what they hold); the row stays as history."""
    rows = read_file(path) if Path(path).exists() else []
    want = {yahoo_symbol(x) for x in symbols}
    removed = []
    for r in rows:
        if r["ticker"] in want and not r["removed"]:
            r["removed"] = today if today > r["added"] else r["added"]
            removed.append(r["ticker"])
    if removed:
        write_file(path, rows)
    return {"removed": removed, "not_found": sorted(want - set(removed))}


def membership(rows: list[dict]) -> dict[str, list[tuple[pd.Timestamp | None, pd.Timestamp | None]]]:
    """ticker -> list of (added, removed) periods; None = open-ended."""
    out: dict[str, list] = {}
    for r in rows:
        lo = pd.Timestamp(r["added"]) if r.get("added") else None
        hi = pd.Timestamp(r["removed"]) if r.get("removed") else None
        out.setdefault(r["ticker"], []).append((lo, hi))
    return out


def member_mask(periods: list[tuple], dates: pd.DatetimeIndex) -> pd.Series:
    """Boolean per date: inside any membership period (added <= d < removed)."""
    ok = pd.Series(False, index=dates)
    for lo, hi in periods:
        m = pd.Series(True, index=dates)
        if lo is not None:
            m &= dates >= lo
        if hi is not None:
            m &= dates < hi
        ok |= m
    return ok
