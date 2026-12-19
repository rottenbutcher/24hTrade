"""실시간 시세 (앱 표시용, 매매에는 쓰지 않음).

Yahoo의 실시간 스트림(yfinance WebSocket, 키 불필요)을 백그라운드 스레드 하나가 받아 종목별 최신가를 보관합니다.
앱 화면은 로컬 서버에 몇 초마다 최신가만 물어봅니다 (Yahoo에 매번 요청하지 않음).
- 스트림은 가격이 바뀔 때만 보내므로, 한동안 체결이 없는 종목(장 마감 지수 등)은 1분봉 조회로 한 번 채웁니다.
- 연결이 끊기면 5초→최대 60초 간격으로 다시 붙습니다. 인터넷이 없으면 저장된 일봉만 보입니다.
- 시간대 구분(미국 동부시간): 장전 04:00–09:30, 정규장 09:30–16:00, 장후 16:00–20:00, 그 밖의 평일 밤은 야간
  (휴장일은 구분하지 않습니다).
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

LOG = logging.getLogger(__name__)
NY = ZoneInfo("America/New_York")
MAX_SYMBOLS = 80          # 한 번에 구독하는 종목 수 상한
SNAPSHOT_AGE = 90.0       # 스트림 체결이 없을 때 1분봉으로 다시 채우는 간격(초)
INTRADAY_AGE = 20.0       # 1일 차트(1분봉) 캐시(초)
SESSION_KO = {"pre": "장전", "regular": "정규장", "post": "장후", "overnight": "야간", "closed": "휴장"}


def session_of(when: datetime) -> str:
    """US equity session for a moment (America/New_York wall clock; holidays are not known here)."""
    t = when.astimezone(NY)
    minutes, wd = t.hour * 60 + t.minute, t.weekday()
    if wd == 5 or (wd == 6 and minutes < 20 * 60) or (wd == 4 and minutes >= 20 * 60):
        return "closed"
    if 4 * 60 <= minutes < 9 * 60 + 30 and wd < 5:
        return "pre"
    if 9 * 60 + 30 <= minutes < 16 * 60 and wd < 5:
        return "regular"
    if 16 * 60 <= minutes < 20 * 60 and wd < 5:
        return "post"
    return "overnight"


def wall_seconds(when: datetime) -> int:
    """Seconds since epoch of the New York wall-clock time, so a chart in UTC shows New York time."""
    return int(when.astimezone(NY).replace(tzinfo=UTC).timestamp())


class LiveFeed:
    def __init__(self, connect=None, snapshot=None):
        self._connect = connect or _yahoo_socket
        self._snapshot = snapshot or _yahoo_snapshot
        self._lock = threading.Lock()
        self._quotes: dict[str, dict] = {}
        self._wanted: dict[str, float] = {}      # symbol -> last time the app asked for it
        self._subscribed: set[str] = set()
        self._snap_at: dict[str, float] = {}
        self._ws = None
        self._thread: threading.Thread | None = None
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="live-snap")
        self.status = "idle"
        self.error = ""

    # ── public ────────────────────────────────────────────────────────────
    def quotes(self, symbols: list[str]) -> dict[str, dict]:
        """Latest known quote for each symbol (missing ones are fetched in the background)."""
        symbols = [s for s in dict.fromkeys(symbols) if s][:MAX_SYMBOLS]
        now = time.time()
        with self._lock:
            for s in symbols:
                self._wanted[s] = now
            for s in [s for s, t in self._wanted.items() if now - t > 300]:  # nobody looked for 5 minutes
                self._wanted.pop(s, None)
            fresh = [s for s in symbols if s not in self._subscribed]
            out = {s: dict(self._quotes[s]) for s in symbols if s in self._quotes}
        self._ensure_thread()
        if fresh and self._ws is not None:
            self._subscribe(fresh)
        for s in symbols:  # nothing streamed lately: fill from 1-minute bars (at most every SNAPSHOT_AGE)
            q = out.get(s)
            if (q is None or now - q.get("received", 0) > SNAPSHOT_AGE) and now - self._snap_at.get(s, 0) > SNAPSHOT_AGE:
                self._snap_at[s] = now
                self._pool.submit(self._fill, s)
        return out

    # ── stream ────────────────────────────────────────────────────────────
    def _ensure_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, name="live-feed", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        delay = 5.0
        while True:
            with self._lock:
                symbols = sorted(self._wanted)
            if not symbols:
                time.sleep(1.0)
                continue
            ws = None
            try:
                self.status = "connecting"
                ws = self._connect()
                self._ws = ws
                with self._lock:
                    self._subscribed = set()
                self._subscribe(symbols)
                self.status, self.error, delay = "live", "", 5.0
                ws.listen(self._on_message)  # blocks until the connection drops
                raise ConnectionError("stream closed")
            except Exception as exc:  # network down, Yahoo closed the socket, ...
                self.status, self.error = "reconnecting", f"{type(exc).__name__}: {exc}"[:200]
                LOG.info("live feed: %s (retry in %.0fs)", self.error, delay)
            finally:
                self._ws = None
                if ws is not None:
                    with contextlib.suppress(Exception):
                        ws.close()
            time.sleep(delay)
            delay = min(delay * 2, 60.0)

    def _subscribe(self, symbols: list[str]) -> None:
        ws = self._ws
        if ws is None:
            return
        with self._lock:  # the app's request and the reconnect loop may race for the same symbols
            symbols = [s for s in symbols if s not in self._subscribed]
            self._subscribed.update(symbols)
        if not symbols:
            return
        try:
            ws.subscribe(symbols)
        except Exception as exc:
            with self._lock:  # try again on the next request
                self._subscribed.difference_update(symbols)
            LOG.info("live subscribe failed: %s", exc)

    def _on_message(self, msg: dict) -> None:
        try:
            sym, price = msg.get("id"), msg.get("price")
            if not sym or price is None:
                return
            when = datetime.fromtimestamp(int(msg.get("time") or time.time() * 1000) / 1000, tz=UTC)
            q = {"symbol": sym, "price": float(price), "time": when.isoformat(), "wall": wall_seconds(when),
                 "ny_date": when.astimezone(NY).date().isoformat(), "session": session_of(when), "source": "stream",
                 "received": time.time()}
            if msg.get("change") is not None:
                q["change"] = float(msg["change"])
            if msg.get("change_percent") is not None:
                q["change_pct"] = float(msg["change_percent"])
            for k in ("day_high", "day_low", "open_price"):
                if msg.get(k) is not None:
                    q[k] = float(msg[k])
            if msg.get("day_volume") is not None:
                q["day_volume"] = float(msg["day_volume"])
            with self._lock:
                self._quotes[sym] = q
        except Exception as exc:  # never let a bad message stop the stream
            LOG.debug("live message skipped: %s", exc)

    def _fill(self, sym: str) -> None:
        try:
            q = self._snapshot(sym)
        except Exception as exc:
            LOG.debug("live snapshot %s failed: %s", sym, exc)
            return
        if not q:
            return
        with self._lock:
            old = self._quotes.get(sym)
            if old is None or old.get("time", "") <= q["time"]:
                self._quotes[sym] = {**q, "received": time.time()}


def _yahoo_socket():
    import yfinance as yf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return yf.WebSocket(verbose=False)


def _yahoo_snapshot(sym: str) -> dict | None:
    """Last 1-minute bar (pre/post market included) as a quote, with the change versus the previous close."""
    bars = intraday_bars(sym, days=5)
    if not bars:
        return None
    last = bars[-1]
    when = datetime.fromisoformat(last["at"])
    q = {"symbol": sym, "price": last["close"], "time": last["at"], "wall": wall_seconds(when),
         "ny_date": when.astimezone(NY).date().isoformat(), "session": session_of(when), "source": "1m"}
    # Indices (^), futures and FX (=) have no pre/after-hours session: their last bar (an index's 16:00 close,
    # VIX until 16:15) is compared with the previous day's last bar. Stocks/ETFs: regular session versus the
    # previous day's close; pre/post/overnight versus the latest regular close (as brokerage apps show it).
    ext = not any(c in sym for c in "^=")
    if not ext:
        t = when.astimezone(NY)
        if sym.startswith("^") and q["session"] == "post" and t.hour * 60 + t.minute <= 16 * 60 + 15:
            q["session"] = "regular"
        prev = [b for b in bars if b["ny_date"] < q["ny_date"]]
    elif q["session"] == "regular":
        prev = [b for b in bars if b["ny_date"] < q["ny_date"] and b["session"] == "regular"]
    else:
        prev = [b for b in bars if b["at"] < last["at"] and b["session"] == "regular"]
    if prev and prev[-1]["close"]:
        q["change"] = q["price"] - prev[-1]["close"]
        q["change_pct"] = (q["price"] / prev[-1]["close"] - 1) * 100
    return q


_intraday_cache: dict[tuple[str, int], tuple[float, list[dict]]] = {}


def intraday_bars(sym: str, days: int = 1) -> list[dict]:
    """1-minute bars with pre/post market from Yahoo (cached INTRADAY_AGE s). ``days``: 1 = the latest day only."""
    key = (sym, days)
    hit = _intraday_cache.get(key)
    if hit and time.time() - hit[0] < INTRADAY_AGE:
        return hit[1]
    import yfinance as yf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = yf.Ticker(sym).history(period="5d", interval="1m", prepost=True, auto_adjust=False)
    rows: list[dict] = []
    if df is not None and not df.empty:
        idx = df.index.tz_convert(NY) if df.index.tz is not None else df.index.tz_localize(NY)
        for ts, r in zip(idx, df.itertuples(index=False), strict=True):
            c = float(r.Close)
            if c != c:  # NaN
                continue
            when = ts.to_pydatetime()
            rows.append({"at": when.astimezone(UTC).isoformat(), "time": wall_seconds(when),
                         "ny_date": when.date().isoformat(), "session": session_of(when),
                         "open": float(r.Open), "high": float(r.High), "low": float(r.Low), "close": c,
                         "volume": float(r.Volume or 0)})
    if days == 1 and rows:
        last_day = rows[-1]["ny_date"]
        rows = [r for r in rows if r["ny_date"] == last_day]
    _intraday_cache[key] = (time.time(), rows)
    return rows
