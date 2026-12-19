"""Order bridge to 한국투자증권 (KIS Developers Open API), US stocks. Mock trading (모의투자) by default.

Each US weekday, after the open, ``run_broker`` turns that day's signal into whole-share limit orders for the
KIS account: it reads the account's holdings and buying power, prices every name with a live KIS quote, applies
today's orders to the paper account's book with the same rules (strategy.decide / execute) to get the target
weights, and sizes them on the part of the account the strategy may use (``budget_usd``) in whole shares,
leaving small drifts alone (``drift_band``). Sells go first, then buys, never more than the buying power. Everything it planned, sent
and got back is written to outputs/broker/<date>.json; ``broker_status`` records the fills afterwards.

Safety: mode "live" also needs the environment variable KIS_ALLOW_LIVE=yes; [broker].enabled = false stops
everything; per-order, per-day and order-count caps abort the whole plan when exceeded; a day is never sent
twice; without keys (or with dry_run) nothing is sent. Credentials come only from the environment
(KIS_APP_KEY, KIS_APP_SECRET, KIS_ACCOUNT = "12345678-01") and are never written or logged.

API facts follow the official samples (github.com/koreainvestment/open-trading-api): mock tr_ids replace the
leading T with V; mock US orders accept only limit orders (ORD_DVSN "00"); order exchange codes are
NASD/NYSE/AMEX and quote codes NAS/NYS/AMS.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from datetime import UTC, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

from . import strategy
from .config import Settings

BASE = {"mock": "https://openapivts.koreainvestment.com:29443", "live": "https://openapi.koreainvestment.com:9443"}
TR = {"buy": "TTTT1002U", "sell": "TTTT1006U", "balance": "TTTS3012R", "psamount": "TTTS3007R",
      "ccnl": "TTTS3035R", "quote": "HHDFS00000300"}
QUOTE_CODE = {"NASD": "NAS", "NYSE": "NYS", "AMEX": "AMS"}
US_EXCHANGES = ("NASD", "NYSE", "AMEX")
ET = ZoneInfo("America/New_York")
DEFAULTS = {"enabled": True, "mode": "mock", "budget_usd": 1000.0, "limit_buffer": 0.005, "drift_band": 0.2,
            "max_order_frac": 1.0, "max_orders": 90, "max_day_frac": 2.5, "min_interval_mock": 0.55, "min_interval_live": 0.08,
            "proxies": {}, "fill_whole_shares": False}


class KisError(RuntimeError):
    pass


def broker_cfg(settings: Settings) -> dict:
    return {**DEFAULTS, **settings.cfg.get("broker", {})}


def _dir(settings: Settings) -> Path:
    d = settings.paths.outputs / "broker"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── HTTP client ──────────────────────────────────────────────────────────────
class KisClient:
    def __init__(self, mode: str, app_key: str, app_secret: str, account: str, session=None,
                 min_interval: float = 0.55, base: str | None = None):
        if mode not in BASE:
            raise ValueError(f"mode must be mock or live, not {mode!r}")
        cano, _, prod = account.partition("-")
        if not (cano.isdigit() and len(cano) == 8 and prod.isdigit() and len(prod) == 2):
            raise ValueError("KIS_ACCOUNT 형식은 '12345678-01' (계좌번호 8자리-상품코드 2자리)입니다")
        if session is None:
            import requests

            session = requests.Session()
        self.mode, self._key, self._secret = mode, app_key, app_secret
        self.cano, self.prod = cano, prod
        self.base, self.http, self.min_interval = base or BASE[mode], session, min_interval
        self._token: str | None = None
        self._last = 0.0
        self.calls = 0

    def __repr__(self) -> str:  # never show credentials
        return f"KisClient(mode={self.mode}, account=****{self.cano[-2:]}-{self.prod})"

    def tr(self, name: str) -> str:
        code = TR[name]
        return "V" + code[1:] if self.mode == "mock" and code[0] in "TJC" else code

    def _wait(self) -> None:
        gap = self.min_interval - (time.monotonic() - self._last)
        if gap > 0:
            time.sleep(gap)
        self._last = time.monotonic()

    def token(self) -> str:
        if self._token is None:
            self._wait()
            r = self.http.request("POST", f"{self.base}/oauth2/tokenP", timeout=15, json={
                "grant_type": "client_credentials", "appkey": self._key, "appsecret": self._secret})
            try:
                body = r.json()
            except ValueError:
                body = {}
            if not body.get("access_token"):
                why = f"{body.get('error_code') or ''} {body.get('error_description') or body.get('msg1') or ''}".strip()
                hint = " (토큰은 1분에 1번만 발급됩니다. 1분 뒤 다시 실행하세요)" if r.status_code == 403 else ""
                raise KisError(f"토큰 발급 실패 (HTTP {r.status_code}): {why[:160]}{hint}")
            self._token = body["access_token"]
        return self._token

    def call(self, method: str, path: str, tr_id: str, params: dict | None = None, body: dict | None = None,
             tr_cont: str = "") -> tuple[dict, dict]:
        headers = {"content-type": "application/json; charset=utf-8", "authorization": f"Bearer {self.token()}",
                   "appkey": self._key, "appsecret": self._secret, "tr_id": tr_id, "custtype": "P",
                   "tr_cont": tr_cont}
        for attempt in range(3):
            self._wait()
            self.calls += 1
            r = self.http.request(method, f"{self.base}{path}", headers=headers, params=params, json=body, timeout=15)
            data = r.json() if r.content else {}
            if data.get("msg_cd") == "EGW00201" and attempt < 2:  # too many calls per second
                time.sleep(1.0 + attempt)
                continue
            if r.status_code != 200 or str(data.get("rt_cd", "1")) != "0":
                raise KisError(f"{tr_id} 실패 (HTTP {r.status_code}) {data.get('msg_cd', '')}: {data.get('msg1', '')}".strip())
            return data, dict(r.headers)
        raise KisError(f"{tr_id}: 호출 한도 초과가 계속됨")

    def _acct(self) -> dict:
        return {"CANO": self.cano, "ACNT_PRDT_CD": self.prod}

    def quote(self, symbol: str, exchange: str) -> float | None:
        data, _ = self.call("GET", "/uapi/overseas-price/v1/quotations/price", TR["quote"],
                            params={"AUTH": "", "EXCD": QUOTE_CODE[exchange], "SYMB": symbol})
        try:
            v = float((data.get("output") or {}).get("last") or 0)
        except ValueError:
            return None
        return v if v > 0 else None

    def balance(self) -> dict[str, dict]:
        """US holdings: {symbol: {qty, orderable, avg_price, price, exchange}} (all three US exchanges)."""
        out: dict[str, dict] = {}
        for ex in US_EXCHANGES:
            fk = nk = cont = ""
            for _ in range(20):
                params = {**self._acct(), "OVRS_EXCG_CD": ex, "TR_CRCY_CD": "USD",
                          "CTX_AREA_FK200": fk, "CTX_AREA_NK200": nk}
                data, hdr = self.call("GET", "/uapi/overseas-stock/v1/trading/inquire-balance", self.tr("balance"),
                                      params=params, tr_cont=cont)
                rows = data.get("output1") or []
                for row in rows if isinstance(rows, list) else [rows]:
                    qty = float(row.get("ovrs_cblc_qty") or 0)
                    sym = str(row.get("ovrs_pdno") or "").strip()
                    if sym and qty > 0:
                        out[sym] = {"qty": qty, "orderable": float(row.get("ord_psbl_qty") or 0),
                                    "avg_price": float(row.get("pchs_avg_pric") or 0),
                                    "price": float(row.get("now_pric2") or 0),
                                    "exchange": str(row.get("ovrs_excg_cd") or ex).strip() or ex}
                if hdr.get("tr_cont") in ("M", "F"):
                    fk, nk, cont = data.get("ctx_area_fk200", ""), data.get("ctx_area_nk200", ""), "N"
                else:
                    break
        return out

    def buying_power(self, symbol: str, exchange: str, price: float) -> float:
        data, _ = self.call("GET", "/uapi/overseas-stock/v1/trading/inquire-psamount", self.tr("psamount"),
                            params={**self._acct(), "OVRS_EXCG_CD": exchange, "OVRS_ORD_UNPR": f"{price:.2f}",
                                    "ITEM_CD": symbol})
        o = data.get("output") or {}
        for k in ("ord_psbl_frcr_amt", "ovrs_ord_psbl_amt", "frcr_ord_psbl_amt1"):
            try:
                if float(o.get(k) or 0) > 0:
                    return float(o[k])
            except ValueError:
                continue
        return 0.0

    def order(self, side: str, symbol: str, exchange: str, qty: int, price: float) -> dict:
        body = {**self._acct(), "OVRS_EXCG_CD": exchange, "PDNO": symbol, "ORD_QTY": str(int(qty)),
                "OVRS_ORD_UNPR": f"{price:.2f}", "CTAC_TLNO": "", "MGCO_APTM_ODNO": "",
                "SLL_TYPE": "00" if side == "SELL" else "", "ORD_SVR_DVSN_CD": "0", "ORD_DVSN": "00"}
        data, _ = self.call("POST", "/uapi/overseas-stock/v1/trading/order", self.tr("sell" if side == "SELL" else "buy"),
                            body=body)
        o = data.get("output") or {}
        return {"odno": o.get("ODNO"), "time": o.get("ORD_TMD"), "msg": data.get("msg1", "")}

    def orders_on(self, day: str) -> list[dict]:
        """Orders and fills placed on ``day`` (US date YYYY-MM-DD)."""
        d = day.replace("-", "")
        rows, fk, nk, cont = [], "", "", ""
        for _ in range(20):
            params = {**self._acct(), "PDNO": "", "ORD_STRT_DT": d, "ORD_END_DT": d, "SLL_BUY_DVSN": "00",
                      "CCLD_NCCS_DVSN": "00", "OVRS_EXCG_CD": "", "SORT_SQN": "DS", "ORD_DT": "", "ORD_GNO_BRNO": "",
                      "ODNO": "", "CTX_AREA_NK200": nk, "CTX_AREA_FK200": fk}
            if self.mode == "mock":
                params["SORT_SQN"] = ""
            data, hdr = self.call("GET", "/uapi/overseas-stock/v1/trading/inquire-ccnl", self.tr("ccnl"),
                                  params=params, tr_cont=cont)
            for r in data.get("output") or []:
                rows.append({"odno": r.get("odno"), "symbol": r.get("pdno"), "side": r.get("sll_buy_dvsn_cd_name"),
                             "qty": float(r.get("ft_ord_qty") or 0), "price": float(r.get("ft_ord_unpr3") or 0),
                             "filled_qty": float(r.get("ft_ccld_qty") or 0),
                             "filled_price": float(r.get("ft_ccld_unpr3") or 0),
                             "unfilled_qty": float(r.get("nccs_qty") or 0), "status": r.get("prcs_stat_name"),
                             "reject": r.get("rjct_rson_name") or ""})
            if hdr.get("tr_cont") in ("M", "F"):
                fk, nk, cont = data.get("ctx_area_fk200", ""), data.get("ctx_area_nk200", ""), "N"
            else:
                break
        return rows


def client_from_env(bc: dict) -> KisClient | None:
    key, secret, acct = (os.environ.get(k, "").strip() for k in ("KIS_APP_KEY", "KIS_APP_SECRET", "KIS_ACCOUNT"))
    if not (key and secret and acct):
        return None
    mode = bc["mode"]
    if mode == "live" and os.environ.get("KIS_ALLOW_LIVE", "").strip().lower() != "yes":
        raise KisError("실계좌(live) 주문은 환경변수 KIS_ALLOW_LIVE=yes 가 함께 있어야 합니다. 지금은 아무 주문도 내지 않았습니다.")
    return KisClient(mode, key, secret, acct, min_interval=float(bc[f"min_interval_{mode}"]))


# ── Planning ─────────────────────────────────────────────────────────────────
def load_exchanges(settings: Settings) -> dict[str, str]:
    path = _dir(settings) / "exchanges.json"
    return json.loads(path.read_text(encoding="utf-8")).get("codes", {}) if path.exists() else {}


def late_signal_for_today(signal: dict, now: datetime) -> bool:
    """True when the daily job ran after today's open (GitHub started it hours late) and so labeled its signal
    for the next session. That signal was computed from data through the previous close — the same information
    a pre-open signal for today would have used — so the broker may trade it today."""
    try:
        made = datetime.fromisoformat(signal["generated_at"]).astimezone(ET)
    except (KeyError, TypeError, ValueError):
        return False
    local = now.astimezone(ET)
    if local.weekday() >= 5 or made.date() != local.date() or made.time() < dtime(9, 30) or made > local:
        return False
    nxt = local.date() + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    as_of = (signal.get("defense") or {}).get("as_of")
    return signal.get("decision_date") == str(nxt) and (as_of is None or as_of < str(local.date()))


def market_open(now: datetime | None = None) -> bool:
    local = (now or datetime.now(UTC)).astimezone(ET)
    return local.weekday() < 5 and dtime(9, 31) <= local.time() <= dtime(15, 45)


def target_weights(settings: Settings, signal: dict, paper_book: strategy.Book, prices: dict[str, float]) -> dict:
    """The paper account's weights after today's orders at ``prices`` (same rules, same book, fractional)."""
    params = strategy.Params.from_cfg(settings.cfg)
    exposure = float(signal.get("exposure", 1.0))
    scores = {r["ticker"]: float(r["score"]) for r in signal.get("ranking", []) if r["ticker"] in prices}
    trial = copy.deepcopy(paper_book)
    sells, buys = strategy.decide(scores, trial, params, exposure)
    strategy.execute(trial, sells, buys, prices, params, signal["decision_date"], exposure)
    eq = trial.equity(prices)
    return {t: p.shares * prices[t] / eq for t, p in trial.positions.items() if t in prices and eq > 0}


def plan_orders(settings: Settings, signal: dict, paper_book: strategy.Book, holdings: dict[str, dict], cash: float,
                prices: dict[str, float], bc: dict) -> dict:
    """Whole-share limit orders that bring the strategy's part of the account to the paper account's weights."""
    universe = set(settings.tradeables) | sleeve_names(signal)
    managed = {t: h for t, h in holdings.items() if t in universe}
    held_value = sum(h["qty"] * prices.get(t, h["price"] or h["avg_price"]) for t, h in managed.items())
    budget = float(bc["budget_usd"])
    equity = held_value + max(0.0, min(cash, budget - held_value))
    weights = target_weights(settings, signal, paper_book, prices)
    weights, substituted = apply_proxies(weights, equity, prices, bc.get("proxies") or {})
    share, sleeve, order = sleeve_targets(signal)
    if share > 0:  # 내 종목 칸: the champion keeps (1 - share), the picks above their own trend line share the rest
        exposure = float(signal.get("exposure", 1.0))
        weights = {t: w * (1 - share) for t, w in weights.items()}
        for t, w in sleeve.items():
            weights[t] = weights.get(t, 0.0) + w * share * exposure
    group = {t: "picks" for t in sleeve_names(signal)} if share > 0 else {}
    fill = bool(bc.get("fill_whole_shares", False))
    buf, band = float(bc["limit_buffer"]), float(bc.get("drift_band", 0.2))
    min_value = float(settings.cfg.get("strategy", {}).get("min_order_value", 1.0))
    orders, skipped = [], []
    for t in sorted(set(weights) | set(managed)):
        price = prices.get(t)
        if not price:
            continue
        want = int(weights.get(t, 0.0) * equity / price + 0.5)  # nearest whole share (cash check below)
        have = int(managed.get(t, {}).get("qty", 0))
        if fill and weights.get(t, 0) > 0 and want == 0 and have >= 1:
            want = 1  # small account: keep the one share bought by the fill step (no daily sell-and-rebuy)
        if weights.get(t, 0) > 0 and want == 0:
            skipped.append(t)
        diff = want - have
        if diff == 0 or abs(diff) * price < min_value:
            continue
        if want > 0 and have > 0 and abs(diff) * price < band * max(want, have) * price:
            continue  # small drift on a kept holding: leave it (avoids daily one-share trades)
        if diff < 0:
            qty = min(-diff, int(managed.get(t, {}).get("orderable", -diff)))
            limit, side = math.floor(price * (1 - buf) * 100) / 100, "SELL"
        else:
            qty, limit, side = diff, math.ceil(price * (1 + buf) * 100) / 100, "BUY"
        if qty > 0:
            orders.append({"side": side, "ticker": t, "name": settings.stock_name(t), "qty": qty,
                           "ref_price": round(price, 2), "limit": limit, "value": round(qty * limit, 2),
                           "target_weight": round(weights.get(t, 0.0), 4), "have": have, "want": want})
    if share > 0:  # nearest-share rounding must not let one part spend the other's budget
        caps = {"core": (1 - share) * equity, "picks": share * equity}
        rank = {t: i for i, t in enumerate(order)}

        def part_value(g: str) -> float:
            qty = {t: int(h.get("qty", 0)) for t, h in managed.items()}
            for o in orders:
                qty[o["ticker"]] = qty.get(o["ticker"], 0) + (o["qty"] if o["side"] == "BUY" else -o["qty"])
            return sum(q * prices[t] for t, q in qty.items() if q > 0 and t in prices and group.get(t, "core") == g)

        for g, cap in caps.items():  # trim the lowest-priority buys first (picks: furthest from the top of the order)
            buys = sorted((o for o in orders if o["side"] == "BUY" and group.get(o["ticker"], "core") == g),
                          key=lambda o: (-rank.get(o["ticker"], -1), weights.get(o["ticker"], 0.0)))
            for o in buys:
                while o["qty"] > 0 and part_value(g) > cap + 1e-9:
                    o["qty"] -= 1
                    o["value"] = round(o["qty"] * o["limit"], 2)
        orders = [o for o in orders if o["qty"] > 0]
    spend = sum(o["value"] for o in orders if o["side"] == "BUY") - sum(o["value"] for o in orders if o["side"] == "SELL")
    if spend > cash + 1e-9:  # never plan more buying than the account can pay for: trim the largest buys
        for o in sorted((o for o in orders if o["side"] == "BUY"), key=lambda o: -o["value"]):
            while spend > cash and o["qty"] > 0:
                o["qty"] -= 1
                o["value"] = round(o["qty"] * o["limit"], 2)
                spend -= o["limit"]
        orders = [o for o in orders if o["qty"] > 0]
    filled = []
    if fill and skipped:  # small account: one share of the highest-weight names that still fit the budget
        sold = sum(o["value"] for o in orders if o["side"] == "SELL")
        bought = sum(o["value"] for o in orders if o["side"] == "BUY")
        avail = min(cash + sold, budget - held_value + sold) - bought
        after = {t: int(managed.get(t, {}).get("qty", 0)) for t in set(managed) | set(weights)}
        for o in orders:
            after[o["ticker"]] = after.get(o["ticker"], 0) + (o["qty"] if o["side"] == "BUY" else -o["qty"])
        room = {"core": (1 - share) * equity, "picks": share * equity}  # each part stays inside its budget
        for t, q in after.items():
            if q > 0 and t in prices:
                room[group.get(t, "core")] -= q * prices[t]
        rank = {t: i for i, t in enumerate(order)}
        for t in sorted(skipped, key=lambda t: (group.get(t, "core") == "picks", -weights[t], rank.get(t, 0))):
            limit = math.ceil(prices[t] * (1 + buf) * 100) / 100
            g = group.get(t, "core")
            if limit <= avail and limit >= min_value and limit <= room[g] + 1e-9:
                room[g] -= limit
                orders.append({"side": "BUY", "ticker": t, "name": settings.stock_name(t), "qty": 1,
                               "ref_price": round(prices[t], 2), "limit": limit, "value": limit,
                               "target_weight": round(weights[t], 4), "have": 0, "want": 1, "fill": True})
                avail -= limit
                filled.append(t)
        skipped = [t for t in skipped if t not in filled]
    orders.sort(key=lambda o: o["side"] != "SELL")  # sells first
    picks_plan = None
    if share > 0:
        picks_plan = {"share": share, "budget_usd": round(share * equity, 2), "hold": list(order),
                      "waiting": sorted(sleeve_names(signal) - set(order))}
    return {"exposure": float(signal.get("exposure", 1.0)), "budget_usd": budget, "managed_value": round(held_value, 2),
            "strategy_equity": round(equity, 2), "orders": orders, "skipped_whole_share": skipped, "picks": picks_plan,
            "filled_one_share": filled, "substituted": substituted, "ignored_holdings": sorted(set(holdings) - universe)}


def sleeve_names(signal: dict) -> set[str]:
    """Every pick on the list (held or waiting): their holdings count as the sleeve's."""
    return {r["ticker"] for r in (signal.get("picks") or {}).get("rows", [])}


def sleeve_targets(signal: dict) -> tuple[float, dict[str, float], list[str]]:
    """(share of the budget, weights within the sleeve, fill priority) — share 0 when the list is empty."""
    p = signal.get("picks") or {}
    if not p.get("rows"):
        return 0.0, {}, []
    share = min(max(float(p.get("share", 0.0)), 0.0), 1.0)
    return share, {t: float(w) for t, w in (p.get("weights") or {}).items()}, list(p.get("order") or [])


def apply_proxies(weights: dict, equity: float, prices: dict, proxies: dict) -> tuple[dict, dict]:
    """Move the weight of a holding whose single share costs more than its slice of the account to a cheaper
    stand-in (e.g. RSP ≈ $210 → SPYM ≈ $85 for a $100 account). Undone automatically once the original fits."""
    out, used = dict(weights), {}
    for t, w in weights.items():
        proxy = proxies.get(t)
        if not proxy or w <= 0 or not prices.get(t) or not prices.get(proxy):
            continue
        if int(w * equity / prices[t] + 0.5) == 0 and int(w * equity / prices[proxy] + 0.5) >= 1:
            out[proxy] = out.get(proxy, 0.0) + out.pop(t)
            used[t] = proxy
    return out, used


def check_caps(plan: dict, bc: dict) -> list[str]:
    """Sanity limits that catch a broken plan (wrong quantities, runaway loops); any breach stops the day."""
    budget = float(bc["budget_usd"])
    per_order, per_day = budget * float(bc["max_order_frac"]), budget * float(bc["max_day_frac"])
    errs = []
    if len(plan["orders"]) > int(bc["max_orders"]):
        errs.append(f"주문 {len(plan['orders'])}건 > 한도 {bc['max_orders']}건")
    big = [o for o in plan["orders"] if o["value"] > per_order]
    if big:
        errs.append(f"1건 한도 ${per_order:,.0f} 초과: " + ", ".join(f"{o['ticker']} ${o['value']:,.0f}" for o in big))
    total = sum(o["value"] for o in plan["orders"])
    if total > per_day:
        errs.append(f"하루 주문 합계 ${total:,.0f} > 한도 ${per_day:,.0f}")
    return errs


# ── Daily run ────────────────────────────────────────────────────────────────
def _closes(settings: Settings) -> dict[str, float]:
    from .model import adjusted_prices
    from .store import Store

    _, closes = adjusted_prices(Store(settings.paths.db), settings.tradeables)
    return {t: float(v) for t, v in closes.ffill().iloc[-1].items() if v == v} if not closes.empty else {}


def _write(settings: Settings, day: str, rec: dict) -> Path:
    path = _dir(settings) / f"{day}.json"
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    (_dir(settings) / "latest.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    write_journal(settings)
    return path


def _order_status(sent: bool, result: dict | None, fill: dict | None, qty: float) -> str:
    if not sent:
        return "계획만"
    if result is None:
        return "미전송"
    if not result.get("ok"):
        return "거부"
    if fill is None:
        return "접수"
    if fill.get("filled_qty", 0) >= qty:
        return "체결"
    return "부분체결" if fill.get("filled_qty", 0) > 0 else "미체결"


def account_view(settings: Settings) -> dict:
    """The broker account as the desktop app shows it: balance, holdings, every order with its outcome, and the
    account value at each run. Built only from outputs/broker/ (no API call, no keys)."""
    d, bc = _dir(settings), broker_cfg(settings)
    per_day, days, latest_acct = [], [], None
    for path in sorted(d.glob("20??-??-??.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        day = path.stem
        fpath = d / f"{day}.fills.json"
        fills = json.loads(fpath.read_text(encoding="utf-8")) if fpath.exists() else {}
        by_odno = {f.get("odno"): f for f in fills.get("orders", []) if f.get("odno")}
        res = {(r["side"], r["ticker"]): r for r in rec.get("results", [])}
        plan = rec.get("plan", {})
        orders = []
        per_day.append(orders)
        for o in plan.get("orders", []):
            r = res.get((o["side"], o["ticker"]))
            f = by_odno.get((r or {}).get("odno"))
            orders.append({"date": day, "side": o["side"], "ticker": o["ticker"], "name": o.get("name") or o["ticker"],
                           "qty": o["qty"], "limit": o["limit"], "ref_price": o.get("ref_price"),
                           "status": _order_status(bool(rec.get("sent")), r, f, o["qty"]),
                           "filled_qty": (f or {}).get("filled_qty"), "filled_price": (f or {}).get("filled_price"),
                           "reason": (r or {}).get("error") or (f or {}).get("reject") or "",
                           "one_share_fill": bool(o.get("fill")), "mode": rec.get("mode")})
        acct = rec.get("account")
        total = None
        if acct is not None:
            latest_acct = {"at": rec.get("run_at"), **acct}
            value = sum(h["qty"] * (h.get("price") or h.get("avg_price") or 0) for h in acct.get("holdings", {}).values())
            total = round(value + float(acct.get("buying_power_usd") or 0), 2)
        days.append({"date": day, "status": STATUS_KO.get(rec.get("status"), rec.get("status")), "mode": rec.get("mode"),
                     "exposure": rec.get("exposure"), "champion": rec.get("champion"), "orders": len(plan.get("orders", [])),
                     "substituted": plan.get("substituted", {}), "errors": rec.get("errors", []), "note": rec.get("note", ""),
                     "total": total, "run_at": rec.get("run_at")})
        if fills.get("holdings") is not None and (latest_acct is None or fills.get("checked_at", "") > (latest_acct.get("at") or "")):
            latest_acct = {"at": fills.get("checked_at"), "holdings": fills["holdings"],
                           "buying_power_usd": (latest_acct or {}).get("buying_power_usd")}
    holdings = []
    for t, h in sorted(((latest_acct or {}).get("holdings") or {}).items()):
        price = h.get("price") or h.get("avg_price") or 0
        cost = h["qty"] * (h.get("avg_price") or 0)
        holdings.append({"ticker": t, "name": settings.stock_name(t), "qty": h["qty"], "avg_price": h.get("avg_price"),
                         "price": price, "value": round(h["qty"] * price, 2), "cost": round(cost, 2),
                         "pnl": round(h["qty"] * price - cost, 2),
                         "pnl_pct": (price / h["avg_price"] - 1) if h.get("avg_price") else None,
                         "managed": t in set(settings.tradeables)})
    value = sum(h["value"] for h in holdings)
    cost = sum(h["cost"] for h in holdings)
    bp = (latest_acct or {}).get("buying_power_usd")
    return {"mode": bc["mode"], "enabled": bc["enabled"], "budget_usd": float(bc["budget_usd"]),
            "connected": latest_acct is not None, "as_of": (latest_acct or {}).get("at"),
            "buying_power": bp, "holdings_value": round(value, 2), "cost": round(cost, 2), "pnl": round(value - cost, 2),
            "pnl_pct": (value / cost - 1) if cost else None,
            "total": round(value + float(bp or 0), 2) if latest_acct is not None else None,
            "latest": days[-1] if days else None, "days": days[::-1], "holdings": holdings,
            "orders": [o for day in reversed(per_day) for o in day]}  # newest day first, plan order within a day


STATUS_KO = {"sent": "주문 전송", "dry run": "계획만", "aborted": "중단(한도)"}
SIDE_KO = {"BUY": "매수", "SELL": "매도"}


def write_journal(settings: Settings) -> Path:
    """outputs/broker/JOURNAL.md: one row per order day (newest first) rebuilt from the day files, so the
    whole trading history reads on GitHub without opening JSON."""
    d, bc = _dir(settings), broker_cfg(settings)
    rows = []
    for path in sorted(d.glob("20??-??-??.json"), reverse=True):
        rec = json.loads(path.read_text(encoding="utf-8"))
        day = path.stem
        plan = rec.get("plan", {})
        res = {(r["side"], r["ticker"]): r for r in rec.get("results", [])}
        orders = []
        for o in plan.get("orders", []):
            r = res.get((o["side"], o["ticker"]))
            mark = "" if r is None else (" ✓접수" if r.get("ok") else f" ✗{r.get('error', '')[:40]}")
            orders.append(f"{SIDE_KO[o['side']]} {o['ticker']} {o['qty']:g}주 ≤${o['limit']:,.2f}{mark}")
        sub = ", ".join(f"{a}→{b}" for a, b in plan.get("substituted", {}).items())
        fills_path = d / f"{day}.fills.json"
        fill_txt, hold_txt = "-", "-"
        if fills_path.exists():
            f = json.loads(fills_path.read_text(encoding="utf-8"))
            done = [x for x in f.get("orders", []) if x.get("filled_qty", 0) > 0]
            fill_txt = ", ".join(f"{x['side']} {x['symbol']} {x['filled_qty']:g}@${x['filled_price']:,.2f}" for x in done) or "체결 없음"
            hold = f.get("holdings", {})
            value = sum(h["qty"] * (h["price"] or h["avg_price"]) for h in hold.values())
            pnl = sum(h["qty"] * ((h["price"] or h["avg_price"]) - h["avg_price"]) for h in hold.values())
            hold_txt = (", ".join(f"{t} {h['qty']:g}주" for t, h in sorted(hold.items())) or "없음") + \
                (f" · 평가 ${value:,.2f} ({pnl:+,.2f})" if hold else "")
        exposure = rec.get("exposure")
        rows.append(f"| {day} | {STATUS_KO.get(rec.get('status'), rec.get('status', '-'))} | {rec.get('mode', '-')} "
                    f"| {'-' if exposure is None else f'{float(exposure):.0%}'} "
                    f"| {'<br>'.join(orders) or '주문 없음'}{f' (대체 {sub})' if sub else ''} | {fill_txt} | {hold_txt} |")
    lines = ["# 증권사 매매일지 (자동 생성)", "",
             f"- 모드: **{'실계좌' if bc['mode'] == 'live' else '모의투자'}** · 전략 예산 ${float(bc['budget_usd']):,.0f}"
             f" · 정수 주 주문 (지정가 ±{float(bc['limit_buffer']):.1%})",
             "- 주문은 평일 미국장 중 첫 실행 때(예약 실행 지연 대비 최대 5회 시도), 체결 확인은 다음 실행 때 기록합니다. 날짜는 미국 날짜입니다.",
             "- 주식 비중 = 하락장 방어가 정한 주식 노출 (0%면 전부 현금).", "",
             "| 날짜 | 상태 | 모드 | 주식 비중 | 주문 | 체결 | 보유 (체결 확인 시점) |", "|---|---|---|---|---|---|---|", *rows]
    path = d / "JOURNAL.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_broker(settings: Settings, dry_run: bool = False, force: bool = False, now: datetime | None = None,
               client: KisClient | None = None) -> dict:
    bc = broker_cfg(settings)
    if not bc["enabled"]:
        return {"status": "disabled", "note": "[broker].enabled = false"}
    sig_path = settings.paths.signals / "latest.json"
    if not sig_path.exists():
        return {"status": "no signal"}
    signal = json.loads(sig_path.read_text(encoding="utf-8"))
    now = now or datetime.now(UTC)
    today = str(now.astimezone(ET).date())
    day = signal["decision_date"]
    rec = {"decision_date": day, "run_at": now.isoformat(timespec="seconds"), "mode": bc["mode"],
           "champion": signal.get("champion"), "exposure": signal.get("exposure")}
    client = client or client_from_env(bc)
    if client is None:
        dry_run = True
        rec["note"] = "KIS 키가 없어 주문 없이 계획만 만들었습니다 (KIS_APP_KEY·KIS_APP_SECRET·KIS_ACCOUNT)."
    if not dry_run and day != today and late_signal_for_today(signal, now):
        rec.update(decision_date=today, signal_date=day,
                   note=f"신호 작업이 개장 뒤에 실행되어 {day} 신호로 저장됐지만, 어제 종가까지의 데이터로 만든 것이라 오늘 주문에 씁니다.")
        day = today
    if not dry_run:
        if day != today:
            return {"status": "stale signal", "decision_date": day, "us_date": today}
        if not market_open(now):
            return {"status": "market closed", "us_time": now.astimezone(ET).strftime("%Y-%m-%d %H:%M")}
        prev = _dir(settings) / f"{day}.json"
        if prev.exists() and not force and json.loads(prev.read_text(encoding="utf-8")).get("sent"):
            return {"status": "already sent", "decision_date": day}
    from .paper import load_book

    paper_book = load_book(settings)
    exch = load_exchanges(settings)
    if client is None:  # plan from the last closes and an empty account of budget_usd
        prices = _closes(settings)
        holdings, cash = {}, float(bc["budget_usd"])
    else:
        holdings = client.balance()
        names = ({r["ticker"] for r in signal.get("ranking", [])} | set(paper_book.positions)
                 | (set(holdings) & set(settings.tradeables)))
        names |= {p for t, p in (bc.get("proxies") or {}).items() if t in names}
        names |= sleeve_names(signal)
        prices = {}
        for t in sorted(names):
            ex = holdings.get(t, {}).get("exchange") if t in holdings else exch.get(t, "NASD")
            ex = ex if ex in QUOTE_CODE else exch.get(t, "NASD")
            p = client.quote(t, ex)
            if p is None:  # wrong exchange guess: try the others once and remember the right one
                for alt in (e for e in US_EXCHANGES if e != ex):
                    if (p := client.quote(t, alt)) is not None:
                        exch[t] = alt
                        break
            if p is not None:
                prices[t] = p
        probe = next(iter(prices), None)
        cash = client.buying_power(probe, exch.get(probe, "NASD"), prices[probe]) if probe else 0.0
        rec["account"] = {"holdings": holdings, "buying_power_usd": cash}
    plan = plan_orders(settings, signal, paper_book, holdings, cash, prices, bc)
    rec["plan"] = plan
    errs = check_caps(plan, bc)
    if errs:
        rec.update(status="aborted", errors=errs, sent=False)
        _write(settings, day, rec)
        return {"status": "aborted", "errors": errs}
    if dry_run:
        rec.update(status="dry run", sent=False)
        _write(settings, day, rec)
        return {"status": "dry run", "orders": len(plan["orders"]), "skipped": plan["skipped_whole_share"]}
    if not force:  # the brokerage is the source of truth: a retried or overlapping run never orders a name twice a day
        placed = {o.get("symbol") for o in client.orders_on(day)}
        dup = sorted({o["ticker"] for o in plan["orders"]} & placed)
        if dup:
            return {"status": "already sent", "decision_date": day, "source": "증권사 주문 내역", "tickers": dup}
    results = []
    for o in plan["orders"]:
        ex = exch.get(o["ticker"], holdings.get(o["ticker"], {}).get("exchange", "NASD"))
        try:
            res = client.order(o["side"], o["ticker"], ex, o["qty"], o["limit"])
            results.append({**o, "exchange": ex, "ok": True, **res})
        except KisError as e:
            results.append({**o, "exchange": ex, "ok": False, "error": str(e)})
    rec.update(status="sent", sent=True, results=results, api_calls=client.calls)
    path = _dir(settings) / "exchanges.json"
    path.write_text(json.dumps({"_note": json.loads(path.read_text(encoding="utf-8")).get("_note", "") if path.exists()
                                else "", "codes": dict(sorted(exch.items()))}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    _write(settings, day, rec)
    ok = sum(r["ok"] for r in results)
    return {"status": "sent", "orders": len(results), "accepted": ok, "rejected": len(results) - ok}


def broker_status(settings: Settings, day: str | None = None, client: KisClient | None = None) -> dict:
    """Record what actually filled for a day's orders, and the account afterwards."""
    bc = broker_cfg(settings)
    client = client or client_from_env(bc)
    if client is None:
        return {"status": "no keys"}
    path = _dir(settings) / "latest.json"
    rec = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    day = day or rec.get("decision_date")
    if not day:
        return {"status": "nothing sent yet"}
    fills = client.orders_on(day)
    holdings = client.balance()
    out = {"decision_date": day, "checked_at": datetime.now(UTC).isoformat(timespec="seconds"), "orders": fills,
           "filled": sum(1 for f in fills if f["filled_qty"] > 0), "unfilled": sum(1 for f in fills if f["unfilled_qty"] > 0),
           "holdings": holdings}
    (_dir(settings) / f"{day}.fills.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_journal(settings)
    return {k: out[k] for k in ("decision_date", "filled", "unfilled")} | {"positions": len(holdings)}
