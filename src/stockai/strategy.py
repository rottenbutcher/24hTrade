"""Long-only daily rules shared by the backtest, the research loop, the replay and paper trading.

Decision before the open of day t from a score per stock (expected h-day log return or a rank score):
- sell a holding when its score <= exit_threshold, it has been held max_hold_days, or (rank_exit > 0)
  its score rank among all stocks has fallen below rank_exit (hysteresis: keeps turnover low)
- buy the best-scoring non-held stocks with score >= entry_threshold up to max_positions
- target weight per position = (1 - cash_buffer) * exposure / max_positions; max_positions = 0 means "every
  stock that has a score that day" (an equal-weight book over a universe whose membership changes)
- rebalance_band > 0: a kept holding whose weight drifts more than band * target from its target is
  resized back to target (needed for an equal-weight book and for switching between strategies)
- exposure (news adjustment x downtrend defense) scales the invested share of the book; when the book is
  more than exposure_band above that share every holding is cut back proportionally (to cash when exposure
  is 0), and a fully invested book (rebalance_band > 0) is scaled back up the same way
- parking (e.g. BIL, 1-3 month Treasury bills): the share taken out of stocks by a lower exposure is held
  in this ETF instead of idle cash, and sold first when exposure comes back
Fills at the day-t open with commission, sell tax and slippage. fractional=True allows fractional shares
(both 미래에셋증권 and 카카오페이증권 offer fractional US-share orders); otherwise whole shares only.
Currency conversion: fx_mode "once" converts won to dollars once at the deposit (fx_fee charged then and
again when converting back); "per_trade" (원화주문) converts on every trade, so fx_fee is added to each side.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

NO_LIMIT = 1e9  # use for entry/exit thresholds or max_hold_days that should never trigger


@dataclass
class Params:
    capital: float = 10_000          # in the universe's currency (USD for US stocks)
    max_positions: int = 5
    entry_threshold: float = 0.004
    exit_threshold: float = 0.0
    max_hold_days: int = 10
    commission: float = 0.001
    sell_tax: float = 0.0
    slippage_bps: float = 5.0
    cash_buffer: float = 0.02
    rank_exit: int = 0               # 0 = off
    rebalance_band: float = 0.0      # 0 = never resize kept holdings
    fractional: bool = False
    min_order_value: float = 0.0     # skip buys/partial sells smaller than this (brokers' minimum order size)
    fx_fee: float = 0.0              # won/dollar conversion spread, as a fraction of the amount converted
    fx_mode: str = "once"            # "once" (hold dollars) or "per_trade" (won orders, converted every trade)
    exposure_band: float = 0.1       # rescale holdings when the invested share is this far from exposure
    parking: str = ""                # ETF that holds the money a lower exposure takes out of stocks ("" = cash)

    @classmethod
    def from_cfg(cls, cfg: dict) -> Params:
        s = dict(cfg.get("strategy", {}))
        if "capital_krw" in s and "capital" not in s:  # older config files
            s["capital"] = s.pop("capital_krw")
        base = cls()
        out = {}
        for k, v in s.items():
            if not hasattr(base, k):
                continue
            kind = type(getattr(base, k))
            out[k] = int(float(v)) if kind is int else bool(v) if kind is bool else kind(v)
        d = cfg.get("defense", {})
        if d.get("enabled", False) and d.get("parking"):  # downtrend defense parks the money taken out of stocks
            out["parking"] = str(d["parking"])
        return cls(**out)

    @property
    def slip(self) -> float:
        return self.slippage_bps / 10_000

    @property
    def fee(self) -> float:
        """Cost per side as a fraction of the trade value (commission, plus conversion for won orders)."""
        return self.commission + (self.fx_fee if self.fx_mode == "per_trade" else 0.0)

    @property
    def opening_cash(self) -> float:
        """Dollars in the account after converting the starting capital (worth ``capital`` at the mid rate)."""
        return self.capital / (1 + self.fx_fee) if self.fx_mode == "once" else self.capital

    def for_universe(self, n: int) -> Params:
        """max_positions = 0 resolves to the number of stocks with a score on the day (equal weight over all)."""
        return self if self.max_positions > 0 else replace(self, max_positions=max(1, int(n)))

    def target_weight(self, exposure: float = 1.0) -> float:
        return (1 - self.cash_buffer) * max(0.0, min(exposure, 1.0)) / max(1, self.max_positions)

    def shares_for(self, value: float, per_share: float) -> float:
        if per_share <= 0 or value <= 0:
            return 0
        if self.fractional:
            return math.floor(value / per_share * 10_000) / 10_000
        return int(value // per_share)


@dataclass
class Position:
    ticker: str
    shares: float
    entry_price: float
    entry_date: str
    held_days: int = 0


@dataclass
class Book:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + sum(p.shares * prices.get(t, p.entry_price) for t, p in self.positions.items())


def _finite(s) -> bool:
    return s is not None and isinstance(s, (int, float)) and math.isfinite(s)


def decide(scores: dict[str, float], book: Book, params: Params, exposure: float = 1.0) -> tuple[list[str], list[str]]:
    """Return (sell tickers, buy tickers ordered by score)."""
    ranked = sorted(((s, t) for t, s in scores.items() if _finite(s)), reverse=True)
    rank = {t: i + 1 for i, (_, t) in enumerate(ranked)}
    sells = []
    for t, pos in book.positions.items():
        if t == params.parking:
            continue
        s = scores.get(t)
        if (not _finite(s) or s <= params.exit_threshold or pos.held_days >= params.max_hold_days
                or (params.rank_exit > 0 and rank.get(t, 10**9) > params.rank_exit)):
            sells.append(t)
    remaining = len([t for t in book.positions if t != params.parking]) - len(sells)
    # With rebalancing, exposure scales every weight; without it, it also limits the number of slots.
    scale = 1.0 if params.rebalance_band > 0 else max(0.0, min(exposure, 1.0))
    slots = max(0, int(round(params.max_positions * scale)) - remaining)
    if exposure <= 0:  # defense or news says stay out: no new positions at all
        slots = 0
    buys = [t for s, t in ranked if t not in book.positions and t != params.parking
            and s >= params.entry_threshold][:slots]
    return sells, buys


def _sell(book: Book, t: str, shares: float, price: float, params: Params, day: str) -> dict | None:
    pos = book.positions.get(t)
    if pos is None or not price or price <= 0 or shares <= 0:
        return None
    shares = min(shares, pos.shares)
    fill = price * (1 - params.slip)
    gross = shares * fill
    cost = gross * (params.fee + params.sell_tax)
    book.cash += gross - cost
    pnl = gross - cost - shares * pos.entry_price
    rec = {"date": day, "ticker": t, "side": "SELL", "shares": round(shares, 4), "price": round(fill, 2),
           "cost": round(cost, 2), "pnl": round(pnl, 2),
           "return": round(fill * (1 - params.fee - params.sell_tax) / pos.entry_price - 1, 5),
           "held_days": pos.held_days}
    pos.shares -= shares
    if pos.shares <= 1e-6:
        del book.positions[t]
    return rec


def _buy(book: Book, t: str, value: float, price: float, params: Params, day: str) -> dict | None:
    if not price or price <= 0:
        return None
    fill = price * (1 + params.slip)
    per_share = fill * (1 + params.fee)
    shares = params.shares_for(min(value, book.cash), per_share)
    if shares <= 0 or shares * fill < params.min_order_value:
        return None
    cost = shares * fill * params.fee
    book.cash -= shares * fill + cost
    pos = book.positions.get(t)
    if pos is None:
        # entry_price includes the buy commission so P&L is net of all costs
        book.positions[t] = Position(t, shares, per_share, day)
    else:
        total = pos.shares + shares
        pos.entry_price = (pos.shares * pos.entry_price + shares * per_share) / total
        pos.shares = total
    return {"date": day, "ticker": t, "side": "BUY", "shares": round(shares, 4), "price": round(fill, 2),
            "cost": round(cost, 2), "pnl": 0.0, "return": 0.0, "held_days": 0}


def execute(book: Book, sells: list[str], buys: list[str], opens: dict[str, float], params: Params,
            day: str, exposure: float = 1.0) -> list[dict]:
    """Apply orders at the given open prices: exits, downsizes, new entries, upsizes. Returns trade records."""
    trades = []
    for t in sells:
        pos = book.positions.get(t)
        if pos is not None and (rec := _sell(book, t, pos.shares, opens.get(t), params, day)):
            trades.append(rec)
    equity = book.equity(opens)
    target = equity * params.target_weight(exposure)
    park_target = equity * (1 - params.cash_buffer) * (1 - max(0.0, min(exposure, 1.0)))
    trades += _park(book, opens, params, day, park_target, equity, sell_only=True)
    trades += _scale_to_exposure(book, opens, params, day, exposure, equity)
    upsizes = []
    if params.rebalance_band > 0 and target > 0:
        for t, pos in list(book.positions.items()):
            if t == params.parking:
                continue
            price = opens.get(t)
            if not price or price <= 0:
                continue
            value = pos.shares * price
            if value > target * (1 + params.rebalance_band) and value - target >= params.min_order_value:
                if rec := _sell(book, t, (value - target) / price, price, params, day):
                    trades.append(rec)
            elif value < target * (1 - params.rebalance_band):
                upsizes.append((t, target - value))
    for t in buys:
        if rec := _buy(book, t, target, opens.get(t), params, day):
            trades.append(rec)
    for t, value in upsizes:
        if rec := _buy(book, t, value, opens.get(t), params, day):
            trades.append(rec)
    trades += _park(book, opens, params, day, park_target, equity, sell_only=False)
    return trades


def _park(book: Book, opens: dict[str, float], params: Params, day: str, target: float, equity: float,
          sell_only: bool) -> list[dict]:
    """Move the parking ETF toward ``target`` dollars: sell the excess first (frees cash for stocks), buy the
    shortfall last (out of cash left after the stock orders). Small gaps (< exposure_band) are left alone."""
    t = params.parking
    price = opens.get(t, 0) if t else 0
    if not t or price <= 0 or equity <= 0:
        return []
    pos = book.positions.get(t)
    value = pos.shares * price if pos else 0.0
    gap = value - target
    if sell_only and pos and (gap > params.exposure_band * equity or (target <= 0 and value > 0)):
        rec = _sell(book, t, pos.shares if target <= 0 else gap / price, price, params, day)
        return [rec] if rec else []
    if not sell_only and -gap > params.exposure_band * equity:
        spare = book.cash - equity * params.cash_buffer
        rec = _buy(book, t, min(-gap, spare), price, params, day)
        return [rec] if rec else []
    return []


def _scale_to_exposure(book: Book, opens: dict[str, float], params: Params, day: str, exposure: float,
                       equity: float) -> list[dict]:
    """Cut every holding proportionally when the book is invested well above the exposure (all of it at 0);
    scale a fully invested book (rebalance_band > 0) back up the same way."""
    priced = {t: opens[t] for t in book.positions if opens.get(t, 0) > 0 and t != params.parking}
    invested = sum(book.positions[t].shares * p for t, p in priced.items())
    if equity <= 0 or invested <= 0:
        return []
    desired = equity * (1 - params.cash_buffer) * max(0.0, min(exposure, 1.0))
    gap = (invested - desired) / equity
    out = []
    if gap > params.exposure_band or (desired <= 0 and invested > 0):
        ratio = desired / invested
        for t, p in priced.items():
            pos = book.positions[t]
            n = pos.shares if ratio <= 0 else pos.shares * (1 - ratio)
            if (ratio <= 0 or n * p >= params.min_order_value) and (rec := _sell(book, t, n, p, params, day)):
                out.append(rec)
    elif params.rebalance_band > 0 and -gap > params.exposure_band:
        ratio = desired / invested
        for t, p in priced.items():
            if rec := _buy(book, t, book.positions[t].shares * p * (ratio - 1), p, params, day):
                out.append(rec)
    return out


def end_of_day(book: Book) -> None:
    for pos in book.positions.values():
        pos.held_days += 1
