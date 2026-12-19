"""내 종목 칸 (picks sleeve): stocks the user chose get ``[picks].share`` of the live budget.

Each day the picks trading above their own ``sma_days`` average are held in equal amounts (a trend filter: the
time-series momentum rule of Faber 2007 / Moskowitz, Ooi & Pedersen 2012, applied to each stock on its own). A
small ``band`` keeps a stock from flipping in and out around the line, the same hysteresis the downtrend defense
uses. The account's downtrend-defense exposure scales the sleeve like the rest of the account, and the broker
keeps the sleeve inside its share of the budget. The user picks the stocks; nothing here recommends any.

Stored in ``universe/picks.csv`` (same columns as the extra-stocks file). A pick outside the S&P 500 is also put
in the extra-stocks file so its prices are collected and it may be traded.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import universe as universe_file
from .config import Settings

DEFAULTS = {"file": "universe/picks.csv", "share": 0.0, "sma_days": 200, "band": 0.02, "max_names": 10}
MAX_PICKS = 20


def picks_cfg(settings: Settings) -> dict:
    return {**DEFAULTS, **settings.cfg.get("picks", {})}


def picks_path(settings: Settings) -> Path:
    return settings.paths.home / picks_cfg(settings)["file"]


def read_picks(settings: Settings) -> list[dict]:
    """The current picks (rows without a removal date), in the order they were added."""
    path = picks_path(settings)
    if not path.exists():
        return []
    rows = [r for r in universe_file.read_file(path) if not r["removed"]]
    return sorted(rows, key=lambda r: (r["added"], r["ticker"]))


def add_pick(settings: Settings, symbol: str, today: str, find=None) -> dict:
    """Add a US stock or ETF. Returns ``files`` = the repository files that changed (to publish)."""
    find = find or universe_file.lookup
    t = universe_file.yahoo_symbol(symbol)
    if not t:
        raise ValueError("티커를 입력하세요")
    path = picks_path(settings)
    rows = universe_file.read_file(path) if path.exists() else []
    active = {r["ticker"] for r in rows if not r["removed"]}
    if t in active:
        return {"added": None, "message": f"{t}: 이미 내 종목 칸에 있습니다", "files": []}
    if len(active) >= MAX_PICKS:
        return {"added": None, "message": f"내 종목 칸은 최대 {MAX_PICKS}개입니다", "files": []}
    files, extra_added = [], False
    known = set(settings.tradeables)
    if t in known:
        row = next((r for r in settings.universe_rows if r["ticker"] == t), None)
        etf = next((e for e in settings.etfs if e["ticker"] == t), None)
        info = {"ticker": t, "name": (row or {}).get("name") or (etf or {}).get("name") or t,
                "sector": (row or {}).get("sector") or ("ETF" if etf else "")}
    else:  # outside the index and the ETF list: collect and trade it as an extra stock too
        extra = settings.universe.get("extra_file")
        if not extra:
            raise ValueError("config.toml [universe] extra_file 이 없어 S&P 500 밖 종목을 넣을 수 없습니다")
        index_rows = [r for r in settings.universe_rows if not r.get("extra")]
        out = universe_file.add_extra(settings.paths.home / extra, index_rows, [t], today, find=find)
        if not out["added"]:
            reason = next(iter(out["skipped"].values()), "추가하지 못했습니다")
            if reason != "이미 추가된 종목입니다":
                return {"added": None, "message": f"{t}: {reason}", "files": []}
        else:
            files.append(extra)
            extra_added = True
        info = next(r for r in universe_file.read_file(settings.paths.home / extra) if r["ticker"] == t)
    rows.append({"ticker": t, "name": info.get("name", t), "sector": info.get("sector", ""), "added": today,
                 "removed": ""})
    universe_file.write_file(path, rows)
    files.append(picks_cfg(settings)["file"])
    return {"added": t, "name": info.get("name", t), "extra_added": extra_added, "files": files}


def remove_pick(settings: Settings, symbol: str, today: str) -> dict:
    """Date the removal; the broker sells the sleeve's share of it at its next run (the extra-stocks entry stays)."""
    t = universe_file.yahoo_symbol(symbol)
    path = picks_path(settings)
    rows = universe_file.read_file(path) if path.exists() else []
    hit = False
    for r in rows:
        if r["ticker"] == t and not r["removed"]:
            r["removed"] = today if today > r["added"] else r["added"]
            hit = True
    if hit:
        universe_file.write_file(path, rows)
    return {"removed": t if hit else None, "files": [picks_cfg(settings)["file"]] if hit else []}


def trend_state(close: pd.Series, days: int, band: float) -> dict:
    """Above/below the moving average with hysteresis, from closes up to the last completed session."""
    close = close.dropna()
    if len(close) < days:
        return {"eligible": False, "hold": False, "reason": f"이력 {len(close)}거래일 ({days}일 평균을 내려면 {days}거래일 필요)",
                "close": float(close.iloc[-1]) if len(close) else None, "sma": None, "gap": None}
    sma = close.rolling(days, min_periods=days).mean()
    on = True
    for c, m in zip(close.to_numpy(), sma.to_numpy(), strict=True):
        if np.isfinite(m):
            if on and c < m * (1 - band):
                on = False
            elif not on and c > m * (1 + band):
                on = True
    c, m = float(close.iloc[-1]), float(sma.iloc[-1])
    reason = "평균선 위 · 보유 대상" if on else "평균선 아래 · 대기 (현금)"
    return {"eligible": True, "hold": bool(on), "reason": reason, "close": round(c, 4), "sma": round(m, 4),
            "gap": round(c / m - 1, 4)}


def evaluate(settings: Settings, decision_date: date | str | None = None, store=None) -> dict:
    """Today's sleeve: each pick's trend state and the equal weights (within the sleeve) of the ones to hold."""
    from .rules import price_panel
    from .store import Store

    pc = picks_cfg(settings)
    rows = read_picks(settings)
    out = {"share": float(pc["share"]), "rule": "trend", "sma_days": int(pc["sma_days"]), "band": float(pc["band"]),
           "rows": [], "weights": {}, "order": [], "as_of": None}
    if not rows:
        return out
    store = store or Store(settings.paths.db)
    panel = price_panel(store, [r["ticker"] for r in rows])
    cut = pd.Timestamp(decision_date) if decision_date else None
    for r in rows:
        t = r["ticker"]
        close = panel.closes[t] if t in panel.closes.columns else pd.Series(dtype=float)
        if cut is not None:
            close = close[close.index < cut]
        st = trend_state(close, int(pc["sma_days"]), float(pc["band"]))
        if len(close.dropna()):
            last = str(close.dropna().index[-1].date())
            out["as_of"] = max(out["as_of"] or last, last)
        else:
            st["reason"] = "시세 없음 (다음 수집 뒤 판단)"
        out["rows"].append({"ticker": t, "name": r.get("name") or t, "added": r["added"], **st})
    hold = sorted((x for x in out["rows"] if x["hold"]), key=lambda x: -(x["gap"] or 0))[: int(pc["max_names"])]
    out["order"] = [x["ticker"] for x in hold]
    out["weights"] = {t: round(1 / len(hold), 6) for t in out["order"]} if hold else {}
    return out
