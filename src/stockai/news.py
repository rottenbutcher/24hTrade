"""News digest files written twice a day by the Claude scheduled task.

Layout: ``news/YYYY/MM/YYYY-MM-DD-am.md`` (human-readable digest) and ``…-am.json`` (structured view
validated here). Standard library only, so the cloud task can validate without heavy installs:
``python -m stockai.news news/2026/12/2026-12-17-am.json``.
"""

from __future__ import annotations

import json
import sys
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path

REGIMES = ("risk_on", "neutral", "risk_off")
SESSIONS = ("am", "pm")
IMPORTANCE = ("high", "medium", "low")


class DigestError(ValueError):
    pass


def _num(obj, key, lo, hi, where):
    v = obj.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise DigestError(f"{where}.{key} must be a number")
    if not lo <= float(v) <= hi:
        raise DigestError(f"{where}.{key}={v} outside [{lo}, {hi}]")
    return float(v)


def validate(d: dict, factor_ids: set[str] | None = None, tickers: set[str] | None = None) -> dict:
    if not isinstance(d, dict):
        raise DigestError("digest must be a JSON object")
    for key in ("date", "session", "generated_at", "regime", "risk_off_prob", "confidence", "factors",
                "headline_summary", "sources"):
        if key not in d:
            raise DigestError(f"missing field: {key}")
    try:
        datetime.fromisoformat(d["date"])
        gen = datetime.fromisoformat(d["generated_at"].replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise DigestError(f"bad date/generated_at: {exc}") from None
    if gen.tzinfo is None:
        raise DigestError("generated_at needs a timezone offset, e.g. +09:00")
    if d["session"] not in SESSIONS:
        raise DigestError(f"session must be one of {SESSIONS}")
    if d["regime"] not in REGIMES:
        raise DigestError(f"regime must be one of {REGIMES}")
    _num(d, "risk_off_prob", 0, 1, "digest")
    _num(d, "confidence", 0, 1, "digest")
    if not isinstance(d["headline_summary"], str) or not d["headline_summary"].strip():
        raise DigestError("headline_summary must be a non-empty string")
    if not isinstance(d["factors"], dict) or not d["factors"]:
        raise DigestError("factors must be a non-empty object")
    for fid, f in d["factors"].items():
        where = f"factors.{fid}"
        if factor_ids is not None and fid not in factor_ids:
            raise DigestError(f"unknown factor id {fid}; allowed: {sorted(factor_ids)}")
        if not isinstance(f, dict):
            raise DigestError(f"{where} must be an object")
        _num(f, "outlook", -1, 1, where)
        _num(f, "confidence", 0, 1, where)
        _num(f, "sensitivity", -1, 1, where)
        if not isinstance(f.get("rationale", ""), str):
            raise DigestError(f"{where}.rationale must be a string")
    for t, v in (d.get("tickers") or {}).items():
        where = f"tickers.{t}"
        if tickers is not None and t not in tickers:
            raise DigestError(f"unknown ticker {t}")
        _num(v, "sentiment", -1, 1, where)
        _num(v, "confidence", 0, 1, where)
    for e in d.get("events_next_48h") or []:
        if not isinstance(e, dict) or "event" not in e:
            raise DigestError("events_next_48h items need an 'event' field")
        if e.get("importance", "medium") not in IMPORTANCE:
            raise DigestError(f"event importance must be one of {IMPORTANCE}")
    if not isinstance(d["sources"], list) or len(d["sources"]) < 3:
        raise DigestError("at least 3 sources are required")
    for s in d["sources"]:
        if not isinstance(s, dict) or not str(s.get("url", "")).startswith("http"):
            raise DigestError("each source needs an http(s) url")
    return d


def _config_ids(home: Path) -> tuple[set[str] | None, set[str] | None]:
    path = home / "config.toml"
    if not path.exists():
        return None, None
    with path.open("rb") as fh:
        cfg = tomllib.load(fh)
    factors = {f["id"] for f in cfg.get("factors", [])}
    tickers = {s["ticker"] for s in cfg.get("universe", {}).get("stocks", [])}
    for key in ("stocks_file", "extra_file"):  # S&P 500 + user-added files: current members (stdlib csv)
        f = cfg.get("universe", {}).get(key)
        if f and (home / f).exists():
            import csv

            with (home / f).open(encoding="utf-8", newline="") as fh:
                tickers |= {r["ticker"].strip() for r in csv.DictReader(fh) if r.get("ticker") and not r.get("removed")}
    return factors or None, tickers or None


def find_home(start: Path) -> Path:
    for folder in [start, *start.parents]:
        if (folder / "config.toml").exists():
            return folder
    return start


def load_digest(path: str | Path, home: Path | None = None) -> dict:
    path = Path(path)
    home = home or find_home(path.resolve().parent)
    factors, tickers = _config_ids(home)
    with path.open(encoding="utf-8") as fh:
        d = json.load(fh)
    d = validate(d, factors, tickers)
    md = path.with_suffix(".md")
    d["_path"] = str(path)
    d["_markdown_path"] = str(md) if md.exists() else None
    return d


def list_digests(news_dir: Path) -> list[Path]:
    return sorted(news_dir.glob("**/*.json"))


def recent_digests(news_dir: Path, now: datetime | None = None, days: float = 3.0,
                   home: Path | None = None) -> tuple[list[dict], list[str]]:
    now = now or datetime.now(UTC)
    good, errors = [], []
    for path in list_digests(news_dir):
        try:
            d = load_digest(path, home)
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        gen = datetime.fromisoformat(d["generated_at"].replace("Z", "+00:00"))
        if timedelta(0) <= now - gen <= timedelta(days=days):
            d["_age_hours"] = (now - gen).total_seconds() / 3600
            good.append(d)
    good.sort(key=lambda d: d["generated_at"])
    return good, errors


def latest_markdown(news_dir: Path) -> tuple[str | None, str | None]:
    files = sorted(news_dir.glob("**/*.md"))
    if not files:
        return None, None
    return files[-1].name, files[-1].read_text(encoding="utf-8")


def main(argv: list[str]) -> int:
    bad = 0
    for p in argv:
        try:
            d = load_digest(p)
            print(f"OK  {p}  ({d['date']} {d['session']}, factors={len(d['factors'])})")
        except Exception as exc:
            bad += 1
            print(f"ERR {p}: {exc}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
