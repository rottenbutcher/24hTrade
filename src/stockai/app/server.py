"""Local HTTP API + static files for the desktop viewer (127.0.0.1 only).

The window (pywebview) and a normal browser load the same page, so the UI can be tested in any browser.
"""

from __future__ import annotations

import json
import logging
import math
import mimetypes
import os
import subprocess
import sys
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from .. import config
from ..store import Store

LOG = logging.getLogger(__name__)
TILE_IDS = ["SPX", "NASDAQ", "DJI", "RUSSELL", "SOX", "VIX", "UST10Y", "UST13W", "DXY", "USDKRW", "WTI", "GOLD",
            "BTC", "NIKKEI"]


def web_dir() -> Path:
    base = getattr(sys, "_MEIPASS", None)
    if base and (Path(base) / "stockai" / "app" / "web").exists():
        return Path(base) / "stockai" / "app" / "web"
    return Path(__file__).resolve().parent / "web"


def clean(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if hasattr(obj, "item"):  # numpy scalar
        return clean(obj.item())
    return obj


def strategy_capital(cfg: dict):
    s = cfg.get("strategy", {})
    return s.get("capital", s.get("capital_krw"))


def read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


class Api:
    def __init__(self, settings: config.Settings):
        self.settings = settings
        self.store = Store(settings.paths.db)
        self.job = {"running": False, "message": "", "progress": 0.0, "finished_at": None, "error": None}
        self._lock = threading.Lock()
        self._coef_cache: dict | None = None
        self._beta_cache: dict[str, dict | None] = {}
        self._quote_start = self._recent_start()
        self._live = None  # 실시간 시세 (처음 요청할 때 시작)

    # ── helpers ──────────────────────────────────────────────────────────
    def _registry(self) -> dict:
        return self.settings.registry()

    def _market_info(self) -> dict:
        bench = self.settings.benchmark
        meta = self._registry().get(bench, {})
        uni = self.settings.universe
        return {"benchmark": bench, "benchmark_label": meta.get("label", bench), "currency": self.settings.currency,
                "market": uni.get("market", "us"), "timezone": uni.get("timezone", "America/New_York"),
                "open_time": uni.get("open_time", "09:30")}

    def _latest_signal(self) -> dict | None:
        return read_json(self.settings.paths.signals / "latest.json")

    def _coefficients(self) -> dict | None:
        cur = read_json(self.settings.paths.coefficients / "current.json")
        if cur:
            return cur
        base = read_json(self.settings.paths.coefficients / "base.json")
        if base:
            return {**base, "state": None}
        if self._coef_cache is None:
            try:
                from ..coefficients import compute_base

                self._coef_cache = {**compute_base(self.settings, write=False), "state": None}
            except Exception as exc:  # no data yet
                LOG.info("coefficients unavailable: %s", exc)
                return None
        return self._coef_cache

    def _quote(self, key: str, meta: dict) -> dict:
        adj = None
        if meta["source"] == "yahoo":  # the list needs ~60 sessions: read about a year, not 20
            df = self.store.read_ohlcv(key, self._quote_start)
            if not df.empty and meta["group"] == "stock":
                df = df[df["volume"].fillna(0) > 0]
            closes = df["close"].dropna() if not df.empty else pd.Series(dtype=float)
            if meta["kind"] == "price" and not df.empty:
                adj = df["adj_close"].reindex(closes.index)
        else:
            closes = self.store.read_series(key)
        if closes.empty:
            return {"id": key, "label": meta["label"], "last": None}
        last = float(closes.iloc[-1])
        prev = float(closes.iloc[-2]) if len(closes) > 1 else last
        if adj is not None and len(adj) > 1 and adj.iloc[-2] > 0 and pd.notna(adj.iloc[-1]):
            # dividend/distribution days: measure the change on adjusted prices
            prev = last / (float(adj.iloc[-1]) / float(adj.iloc[-2]))
        is_rate = meta["kind"] == "rate"
        spark = closes.tail(60)
        return {
            "id": key, "label": meta["label"], "kind": meta["kind"], "last": last, "date": str(closes.index[-1].date()),
            "change": last - prev,
            "change_pct": None if is_rate or prev == 0 else (last / prev - 1) * 100,
            "spark": [float(v) for v in spark.to_numpy()],
        }

    # ── endpoints ────────────────────────────────────────────────────────
    def universe(self, _q) -> dict:
        reg = self._registry()
        sig = self._latest_signal() or {}
        by_ticker = {r["ticker"]: r for r in sig.get("ranking", [])}
        stocks = []
        for s in self.settings.stocks:
            q = self._quote(s["ticker"], reg[s["ticker"]])
            r = by_ticker.get(s["ticker"])
            q.update({"name": s.get("name", s["ticker"]), "sector": s.get("sector", ""), "extra": bool(s.get("extra")),
                      "added": s.get("added") if s.get("extra") else None,
                      "score": r["score"] if r else None, "action": r["action"] if r else None})
            stocks.append(q)
        for e in self.settings.etfs:  # tradeable ETFs follow the stocks, grouped as "ETF · category"
            if e["ticker"] not in reg:
                continue
            q = self._quote(e["ticker"], reg[e["ticker"]])
            if q.get("last") is None:  # not collected yet
                continue
            r = by_ticker.get(e["ticker"])
            q.update({"name": e.get("name", e["ticker"]), "sector": f"ETF · {e.get('category', '')}", "etf": True,
                      "score": r["score"] if r else None, "action": r["action"] if r else None})
            stocks.append(q)
        markets = []
        for m in self.settings.market:
            q = self._quote(m["id"], reg[m["id"]])
            q.update({"name": m.get("label", m["id"]), "region": m.get("region")})
            markets.append(q)
        macro = []
        for f in self.settings.cfg.get("fred", []):  # 미국 거시 지표 (FRED): 클릭하면 큰 차트
            if f["id"] in reg:
                q = self._quote(f["id"], reg[f["id"]])
                q.update({"name": f.get("label", f["id"]), "group": "macro"})
                macro.append(q)
        stock_dates = [s["date"] for s in stocks if s.get("date")]
        as_of = max(stock_dates) if stock_dates else None
        from ..picks import read_picks

        return {"stocks": stocks, "markets": markets, "macro": macro, "as_of": as_of, **self._market_info(),
                "signal_date": sig.get("decision_date"), "home": str(self.settings.paths.home),
                "picks": [r["ticker"] for r in read_picks(self.settings)]}

    def _composite(self, key: str) -> dict:
        cid = key.split(":", 1)[1]
        path = self.settings.paths.coefficients / "composites.csv"
        if not path.exists():
            raise KeyError("복합 지표 파일이 없습니다 (클라우드 동기화 후 표시)")
        df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
        if cid not in df.columns:
            raise KeyError(f"unknown composite {cid}")
        meta = ((self._coefficients() or {}).get("composites") or {}).get(cid, {})
        rows = [{"time": d.strftime("%Y-%m-%d"), "value": float(v)} for d, v in df[cid].dropna().items()]
        bdf = self.store.read_ohlcv(self.settings.benchmark)
        bench = [{"time": d.strftime("%Y-%m-%d"), "value": float(v)} for d, v in bdf["close"].dropna().items()]
        return {"id": key, "label": meta.get("label", cid), "kind": "line", "group": "composite", "rows": rows,
                "description": meta.get("description", ""), "benchmark": bench,
                "benchmark_id": self.settings.benchmark, "benchmark_label": "S&P 500", "trades": [], "live_trades": [],
                "signal": None, "holding": None, "paper_position": None}

    def ohlcv(self, q) -> dict:
        key = q.get("id", [""])[0]
        if key.startswith("composite:"):
            return self._composite(key)
        reg = self._registry()
        if key not in reg:
            raise KeyError(f"unknown id {key}")
        meta = reg[key]
        if meta["source"] == "yahoo":
            df = self.store.read_ohlcv(key)
            rows = [
                {"time": d.strftime("%Y-%m-%d"), "open": o, "high": h, "low": low, "close": c, "volume": v}
                for d, o, h, low, c, v in zip(df.index, df["open"], df["high"], df["low"], df["close"],
                                              df["volume"].fillna(0), strict=True)
                if pd.notna(o) and pd.notna(c) and pd.notna(h) and pd.notna(low)
            ]
            kind = "candle"
        else:
            s = self.store.read_series(key)
            rows = [{"time": d.strftime("%Y-%m-%d"), "value": float(v)} for d, v in s.items()]
            kind = "line"
        bench_id = self.settings.benchmark
        bdf = self.store.read_ohlcv(bench_id)
        bench = [{"time": d.strftime("%Y-%m-%d"), "value": float(v)} for d, v in bdf["close"].dropna().items()]
        trades = []
        tpath = self.settings.paths.paper / "trades.csv"
        if tpath.exists():
            tr = pd.read_csv(tpath)
            tr = tr[tr["ticker"] == key]
            trades = tr.to_dict(orient="records")
        sig = self._latest_signal() or {}
        signal = next((r for r in sig.get("ranking", []) if r["ticker"] == key), None)
        acct = self._account()
        live_trades = [{"date": o["date"], "side": o["side"], "qty": o["filled_qty"], "price": o["filled_price"]}
                       for o in acct["orders"] if o["ticker"] == key and (o.get("filled_qty") or 0) > 0]
        holding = next((h for h in acct["holdings"] if h["ticker"] == key), None)
        paper = read_json(self.settings.paths.paper / "book.json") or {}
        paper_pos = next((p for p in paper.get("positions", []) if p.get("ticker") == key), None)
        return {"id": key, "label": meta["label"], "kind": kind, "group": meta["group"], "rows": rows,
                "live_trades": sorted(live_trades, key=lambda t: t["date"]), "holding": holding, "paper_position": paper_pos,
                "benchmark": bench if key != bench_id else [], "benchmark_id": bench_id,
                "benchmark_label": reg.get(bench_id, {}).get("label", bench_id), "trades": trades, "signal": signal,
                "signal_date": sig.get("decision_date"), "validation": sig.get("validation")}

    def dashboard(self, _q) -> dict:
        reg = self._registry()
        tiles = [self._quote(k, reg[k]) for k in TILE_IDS if k in reg]
        coef = self._coefficients() or {}
        hist = {}
        cpath = self.settings.paths.coefficients / "composites.csv"
        if cpath.exists():
            df = pd.read_csv(cpath, parse_dates=["date"]).set_index("date").tail(260)
            hist = {c: [float(v) if pd.notna(v) else None for v in df[c]] for c in df.columns}
        return {"tiles": tiles, "composites": coef.get("composites", {}), "composite_history": hist}

    def coefficients(self, q) -> dict:
        key = q.get("id", [""])[0]
        coef = self._coefficients()
        if not coef:
            return {"available": False}
        sig = self._latest_signal() or {}
        signal = next((r for r in sig.get("ranking", []) if r["ticker"] == key), None)
        styles = coef.get("styles")
        if styles is None:  # current.json written before style factors existed: read them from base.json
            styles = (read_json(self.settings.paths.coefficients / "base.json") or {}).get("styles")
        styles = styles or {}
        return {
            "style": (styles.get("stocks") or {}).get(key),
            "style_meta": {k: styles.get(k) for k in ("as_of", "factors", "groups", "composite_groups")} if styles else None,
            "available": True, "as_of": coef.get("as_of"), "factors": coef.get("factors", {}),
            "stock": coef.get("sensitivities", {}).get(key), "state": coef.get("state"),
            "exposure": coef.get("exposure"), "last_adjusted_at": coef.get("last_adjusted_at"),
            "model": coef.get("model", {}), "signal": signal, "horizon_days": coef.get("horizon_days"),
        }

    def signals(self, _q) -> dict:
        sig = self._latest_signal()
        book = read_json(self.settings.paths.paper / "book.json")
        eq_path = self.settings.paths.paper / "equity.csv"
        equity = pd.read_csv(eq_path).to_dict(orient="records") if eq_path.exists() else []
        tr_path = self.settings.paths.paper / "trades.csv"
        trades = pd.read_csv(tr_path).tail(30).iloc[::-1].to_dict(orient="records") if tr_path.exists() else []
        root = self.settings.paths.paper
        summary = read_json(root / "summary.json") or {}
        preview = read_json(root / "preview" / "summary.json")
        equity = [r for r in equity if r.get("mode") != "replay"]
        return {"signal": sig, "book": book, "equity": equity, "trades": trades, "summary": summary, "preview": preview,
                "capital": summary.get("capital") or strategy_capital(self.settings.cfg), **self._market_info()}

    def _recent_start(self) -> str | None:
        """About 400 days before the newest stored session: enough for the list's 1-day change and 60-day spark."""
        try:
            with self.store.connect() as con:
                last = con.execute("SELECT max(date) FROM ohlcv WHERE ticker=?", (self.settings.benchmark,)).fetchone()[0]
        except Exception:
            last = None
        return (pd.Timestamp(last) - pd.Timedelta(days=400)).strftime("%Y-%m-%d") if last else None

    def _account(self) -> dict:
        from ..broker import account_view

        try:
            return account_view(self.settings)
        except Exception as exc:  # a half-written record must not break the app
            LOG.warning("broker records unreadable: %s", exc)
            return {"connected": False, "orders": [], "holdings": [], "days": [], "error": str(exc)}

    def account(self, _q) -> dict:
        """실계좌(증권사 기록) + 모의계좌(장부) for the 내 계좌 tab."""
        root = self.settings.paths.paper
        book = read_json(root / "book.json")
        summary = read_json(root / "summary.json") or {}
        eq_path, tr_path = root / "equity.csv", root / "trades.csv"
        equity = pd.read_csv(eq_path).to_dict(orient="records") if eq_path.exists() else []
        trades = pd.read_csv(tr_path).iloc[::-1].to_dict(orient="records") if tr_path.exists() else []
        sig = self._latest_signal() or {}
        return {"live": self._account(),
                "paper": {"book": book, "summary": summary, "capital": summary.get("capital") or strategy_capital(self.settings.cfg),
                          "equity": [r for r in equity if r.get("mode") != "replay"],
                          "trades": [t for t in trades if t.get("mode") != "replay"][:300]},
                "signal": {"decision_date": sig.get("decision_date"), "exposure": sig.get("exposure"),
                           "defense": sig.get("defense"), "champion": (sig.get("validation") or {}).get("description"),
                           "orders": sig.get("orders")},
                "picks": self._picks_view(sig),
                **self._market_info()}

    def _picks_view(self, sig: dict) -> dict:
        """내 종목 칸: each pick's trend state from the local prices (fresher than the last cloud signal)."""
        from ..picks import evaluate, picks_cfg

        try:
            ev = evaluate(self.settings)
        except Exception as exc:  # no data yet
            pc = picks_cfg(self.settings)
            ev = {"share": float(pc["share"]), "sma_days": int(pc["sma_days"]), "rows": [], "weights": {},
                  "order": [], "error": str(exc)[:200]}
        budget = float(self.settings.cfg.get("broker", {}).get("budget_usd", 0) or 0)
        exposure = sig.get("exposure")
        ev["budget_usd"] = round(budget * ev["share"], 2)
        ev["target_usd"] = round(budget * ev["share"] * float(exposure), 2) if exposure is not None else None
        ev["signal_date"] = sig.get("decision_date")
        return ev

    def coef_history(self, q) -> dict:
        """News-adjusted factor outlooks at each adjustment, and the selected stock's rolling β."""
        key = q.get("id", [""])[0]
        snaps = []
        for p in sorted((self.settings.paths.coefficients / "history").glob("*.json")):
            d = read_json(p) or {}
            st = d.get("state") or {}
            snaps.append({"date": p.stem, "risk_off": st.get("risk_off"), "exposure": d.get("exposure"),
                          "factors": {f: {"outlook": v.get("outlook"), "multiplier": v.get("multiplier")}
                                      for f, v in (st.get("factors") or {}).items()}})
        betas = None
        if key and key in {s["ticker"] for s in self.settings.stocks}:
            if key not in self._beta_cache:
                try:
                    from ..coefficients import beta_history

                    self._beta_cache[key] = beta_history(self.settings, key)
                except Exception as exc:
                    LOG.info("beta history unavailable for %s: %s", key, exc)
                    self._beta_cache[key] = None
            betas = self._beta_cache[key]
        return {"snapshots": snaps, "betas": betas}

    def news(self, _q) -> dict:
        from ..news import latest_markdown, list_digests

        name, text = latest_markdown(self.settings.paths.news)
        items = []
        for p in list_digests(self.settings.paths.news)[-20:][::-1]:
            d = read_json(p) or {}
            items.append({"file": p.name, "date": d.get("date"), "session": d.get("session"),
                          "regime": d.get("regime"), "headline": d.get("headline_summary", "")[:200]})
        return {"latest_name": name, "markdown": text, "items": items}

    def news_file(self, q) -> dict:
        name = Path(q.get("file", [""])[0]).name
        for p in self.settings.paths.news.glob(f"**/{Path(name).stem}.md"):
            return {"name": p.name, "markdown": p.read_text(encoding="utf-8")}
        return {"name": name, "markdown": None}

    def status(self, _q) -> dict:
        return dict(self.job)

    def refresh(self, _q) -> dict:
        with self._lock:
            if self.job["running"]:
                return {"started": False, "message": "이미 실행 중입니다"}
            self.job.update(running=True, message="시작", progress=0.0, error=None)
        threading.Thread(target=self._refresh_job, daemon=True).start()
        return {"started": True}

    def _refresh_job(self) -> None:
        from ..collect import collect

        def progress(msg, frac):
            self.job.update(message=msg, progress=frac)

        try:
            report = collect(self.settings, progress=progress)
            self._coef_cache = None
            self._beta_cache.clear()
            self._quote_start = self._recent_start()
            self.job.update(message=f"완료: 성공 {len(report['ok'])} · 실패 {len(report['failed'])}", progress=1.0)
        except Exception as exc:
            LOG.exception("refresh failed")
            self.job.update(error=str(exc), message="실패")
        finally:
            self.job.update(running=False, finished_at=datetime.now(UTC).isoformat(timespec="seconds"))

    # ── 빠른 모의매매 ─────────────────────────────────────────────────────────────
    def sim_options(self, _q) -> dict:
        from ..sim import options

        return options(self.settings)

    # ── 실시간 시세 (표시용) ───────────────────────────────────────────────
    def _yahoo_symbols(self, ids: list[str]) -> dict[str, str]:
        reg = self._registry()
        return {i: reg[i]["symbol"] for i in ids if i in reg and reg[i].get("source") == "yahoo" and reg[i].get("symbol")}

    def live(self, q) -> dict:
        from .live import SESSION_KO, LiveFeed, session_of

        if self._live is None:
            self._live = LiveFeed()
        ids = [x for x in (q.get("ids", [""])[0] or "").split(",") if x][:80]
        sym = self._yahoo_symbols(ids)
        got = self._live.quotes(list(sym.values()))
        now = datetime.now(UTC)
        quotes = {}
        for i, s in sym.items():
            if s in got:
                quotes[i] = {k: v for k, v in got[s].items() if k != "received"}
        sess = session_of(now)
        return {"status": self._live.status, "error": self._live.error, "now": now.isoformat(),
                "session": sess, "session_ko": SESSION_KO[sess], "quotes": quotes}

    def intraday(self, q) -> dict:
        from .live import SESSION_KO, intraday_bars

        i = (q.get("id", [""])[0] or "").strip()
        sym = self._yahoo_symbols([i]).get(i)
        if not sym:
            raise ValueError("이 항목은 분 단위 시세가 없습니다 (FRED·복합 지표)")
        rows = intraday_bars(sym, days=1)
        return {"id": i, "symbol": sym, "rows": rows, "date": rows[-1]["ny_date"] if rows else None,
                "sessions": SESSION_KO}

    def simulate(self, q) -> dict:
        from ..sim import simulate

        g = lambda k, d="": (q.get(k, [d])[0] or d)  # noqa: E731
        return simulate(self.settings, g("start"), g("end"), float(g("capital", "1000")), g("strategy", "champion"),
                        g("defense", "1") != "0")

    # ── 매매 대상 종목 추가·제외 (S&P 500 밖) ────────────────────────────────────
    def _extra_path(self):
        f = self.settings.universe.get("extra_file")
        if not f:
            raise ValueError("config.toml [universe] extra_file 이 설정되지 않았습니다")
        return f, self.settings.paths.home / f

    def universe_add(self, q) -> dict:
        from ..cli import market_today
        from ..collect import collect
        from ..universe import add_extra

        t = (q.get("ticker", [""])[0] or "").strip()
        if not t:
            raise ValueError("티커를 입력하세요")
        f, path = self._extra_path()
        index_rows = [r for r in self.settings.universe_rows if not r.get("extra")]
        out = add_extra(path, index_rows, [t], market_today(self.settings))
        if not out["added"]:
            return {"ok": False, "message": next(iter(out["skipped"].values()), "추가하지 못했습니다")}
        t = out["added"][0]
        self.settings.__dict__.pop("membership", None)
        rep = collect(self.settings, only={t})  # this ticker's price history, so the chart shows at once
        cloud = self._publish_extra(f, f"universe: add {t}")
        return {"ok": True, "ticker": t, "collected": t in rep.get("ok", []),
                "message": f"{t} 추가 완료. 다음 클라우드 실행부터 신호·매매 대상입니다. {cloud}"}

    def universe_remove(self, q) -> dict:
        from ..cli import market_today
        from ..universe import remove_extra

        t = (q.get("ticker", [""])[0] or "").strip()
        f, path = self._extra_path()
        out = remove_extra(path, [t], market_today(self.settings))
        if not out["removed"]:
            return {"ok": False, "message": f"{t}: 추가된 종목이 아닙니다 (S&P 500 종목은 뺄 수 없습니다)"}
        self.settings.__dict__.pop("membership", None)
        cloud = self._publish_extra(f, f"universe: remove {t}")
        return {"ok": True, "message": f"{t} 제외. 보유 중이면 다음 자동 실행에서 매도합니다. {cloud}"}

    # ── 내 종목 칸 (picks sleeve) ─────────────────────────────────────────
    def picks_add(self, q) -> dict:
        from ..cli import market_today
        from ..collect import collect
        from ..picks import add_pick, picks_cfg

        t = (q.get("ticker", [""])[0] or "").strip()
        out = add_pick(self.settings, t, market_today(self.settings))
        if not out["added"]:
            return {"ok": False, "message": out["message"]}
        t = out["added"]
        self.settings.__dict__.pop("membership", None)
        collected = True
        if out["extra_added"]:  # a stock outside the index: its price history, so the trend line shows at once
            collected = t in collect(self.settings, only={t}).get("ok", [])
        cloud = self._publish_files(out["files"], f"picks: add {t}")
        share = round(float(picks_cfg(self.settings)["share"]) * 100)
        extra = " S&P 500 밖 종목이라 추가 종목 목록에도 넣었습니다." if out["extra_added"] else ""
        return {"ok": True, "ticker": t, "collected": collected,
                "message": f"{t} 내 종목 칸에 추가 (실계좌 예산의 {share}% 칸, 200일 평균선 위일 때 보유).{extra} {cloud}"}

    def picks_remove(self, q) -> dict:
        from ..cli import market_today
        from ..picks import remove_pick

        t = (q.get("ticker", [""])[0] or "").strip()
        out = remove_pick(self.settings, t, market_today(self.settings))
        if not out["removed"]:
            return {"ok": False, "message": f"{t}: 내 종목 칸에 없는 종목입니다"}
        cloud = self._publish_files(out["files"], f"picks: remove {out['removed']}")
        return {"ok": True, "message": f"{out['removed']} 내 종목 칸에서 뺐습니다. 이 칸으로 산 주식은 다음 자동 실행에서 매도합니다. {cloud}"}

    def _publish_extra(self, rel: str, message: str) -> str:
        return self._publish_files([rel], message)

    def _publish_files(self, rels: list[str], message: str) -> str:
        """Commit only these files and push them, so the cloud jobs use them. Stops (and says so) rather
        than merge anything when the local copy is not a clean fast-forward of the cloud."""
        home = self.settings.paths.home
        rel = " · ".join(rels)
        if not (home / ".git").exists():
            return f"이 폴더는 Git 저장소가 아니라 이 PC에만 반영됐습니다. 클라우드에도 넣으려면 GitHub 저장소의 {rel}에 같은 줄을 추가하세요."

        def git(*args):
            return subprocess.run(["git", *args], cwd=home, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=90, env=GIT_ENV,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

        try:
            for _ in range(2):
                for step in (("fetch", "-q", "origin", "main"), ("merge", "--ff-only", "-q", "FETCH_HEAD")):
                    out = git(*step)
                    if out.returncode != 0:
                        return f"클라우드 반영은 못 했습니다 (git {step[0]}: {(out.stderr or out.stdout).strip()[-200:]})."
                git("add", "--", *rels)
                if git("diff", "--cached", "--quiet", "--", *rels).returncode != 0:
                    out = git("commit", "-q", "-m", message, "--", *rels)
                    if out.returncode != 0:
                        return f"클라우드 반영은 못 했습니다 (git commit: {(out.stderr or out.stdout).strip()[-200:]})."
                if git("push", "-q", "origin", "HEAD:main").returncode == 0:
                    return "클라우드 저장소에도 반영했습니다."
            return "클라우드 반영은 못 했습니다 (push 거부). 잠시 뒤 다시 시도하세요."
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"클라우드 반영은 못 했습니다 (git 실행 실패: {exc})."

    def sync(self, _q) -> dict:
        home = self.settings.paths.home
        if not (home / ".git").exists():
            return {"ok": False, "message": "이 폴더는 Git 저장소가 아닙니다. 클라우드 저장소를 clone한 폴더에서 실행하세요."}
        try:
            out = subprocess.run(["git", "pull", "--ff-only"], cwd=home, capture_output=True, text=True, encoding="utf-8",
                                 errors="replace", timeout=60, env=GIT_ENV,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "message": f"git 실행 실패: {exc}"}
        self._coef_cache = None
        self._beta_cache.clear()
        msg = (out.stdout + out.stderr).strip()[-600:]
        return {"ok": out.returncode == 0, "message": msg or "완료"}


GIT_ENV = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
ROUTES_GET = {"universe", "ohlcv", "dashboard", "coefficients", "signals", "news", "news_file", "status", "account",
              "coef_history", "sim_options", "simulate", "live", "intraday"}
ROUTES_POST = {"refresh", "sync", "universe_add", "universe_remove", "picks_add", "picks_remove"}


def make_handler(api: Api):
    root = web_dir()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the console quiet
            LOG.debug(fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200) -> None:
            body = json.dumps(clean(obj), ensure_ascii=False, allow_nan=False, default=str).encode("utf-8")
            self._send(code, body, "application/json; charset=utf-8")

        def _api(self, name: str, routes: set[str]) -> None:
            if name not in routes:
                return self._json({"error": "not found"}, 404)
            try:
                self._json(getattr(api, name)(parse_qs(urlparse(self.path).query)))
            except Exception as exc:
                LOG.exception("api %s failed", name)
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

        def do_GET(self):
            path = urlparse(self.path).path
            if path.startswith("/api/"):
                return self._api(path[5:], ROUTES_GET)
            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            target = (root / rel).resolve()
            if root.resolve() not in target.parents and target != root.resolve() or not target.is_file():
                return self._send(404, b"not found", "text/plain")
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript",):
                ctype += "; charset=utf-8"
            self._send(200, target.read_bytes(), ctype)

        def do_POST(self):
            path = urlparse(self.path).path
            if not path.startswith("/api/"):
                return self._send(404, b"not found", "text/plain")
            return self._api(path[5:], ROUTES_POST)

    return Handler


def start_server(settings: config.Settings, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    mimetypes.add_type("application/javascript", ".js")
    mimetypes.add_type("text/css", ".css")
    api = Api(settings)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(api))
    httpd.daemon_threads = True
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, url
