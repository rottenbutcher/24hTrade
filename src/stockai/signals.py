"""Daily signal: model forecast + news-adjusted factor overlay → ranked scores and suggested orders."""

from __future__ import annotations

import copy
import json
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import defense, rules, strategy
from .adjust import load_current, overlay, run_adjust
from .config import Settings
from .features import build_dataset
from .model import _model_cfg, adjusted_prices, feature_frame, load_model, postprocess, read_gate, sector_map
from .store import Store


def signal_ready(settings: Settings, now: datetime | None = None) -> str | None:
    """The decision date if ``latest.json`` already targets the next session (made by an earlier run today)."""
    path = settings.paths.signals / "latest.json"
    if not path.exists():
        return None
    try:
        day = json.loads(path.read_text(encoding="utf-8")).get("decision_date")
    except ValueError:
        return None
    uni = settings.universe
    want = next_decision_date(now, tz=uni.get("timezone", "America/New_York"), open_time=uni.get("open_time", "09:30"))
    return day if day == str(want) else None


def next_decision_date(now: datetime | None = None, tz: str = "America/New_York", open_time: str = "09:30") -> date:
    """The next weekday session whose open (local exchange time) has not happened yet."""
    local = (now or datetime.now(UTC)).astimezone(ZoneInfo(tz))
    d = local.date()
    if local.weekday() < 5 and local.time() < time.fromisoformat(open_time):
        return d
    d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def score_rows(settings: Settings, decision_date: date, model=None, current: dict | None = None) -> pd.DataFrame:
    if model is None:
        model, _ = load_model(settings)
    mc = _model_cfg(settings)
    span = int(mc["smooth"])
    # Only the last few sessions are scored (features still see the whole history): ~10x faster for 500 stocks.
    since = pd.Timestamp(decision_date) - pd.Timedelta(days=int(3 * max(span, 1) * 1.6) + 10)
    ds = build_dataset(settings, decision_date=decision_date, rows_from=since.date())
    day = pd.Timestamp(decision_date)
    if not (ds.frame["date"] == day).any():
        raise RuntimeError(f"{decision_date} 예측 행이 없습니다")
    # Smoothing averages each stock's recent predictions, so score the last few sessions too (same model).
    days = np.sort(ds.frame.loc[ds.frame["date"] <= day, "date"].unique())[-(3 * span if span > 1 else 1):]
    rows = ds.frame[ds.frame["date"].isin(days)].copy()
    rows, _ = feature_frame(rows, ds.feature_cols, mc["features"], sector_map(settings))
    X = rows.reindex(columns=model.features)
    rows["ml"] = postprocess(rows, model.predict(X), mc["neutralize"], span)
    rows = rows[rows["date"] == day].copy()
    current = current or load_current(settings) or run_adjust(settings, dry_run=True)["coefficients"]
    overlays = [overlay(current, t) for t in rows["ticker"]]
    rows["overlay"] = [o[0] for o in overlays]
    rows["contrib"] = [o[1] for o in overlays]
    rows["score"] = rows["ml"] + rows["overlay"]
    return rows[["date", "ticker", "ml", "overlay", "score", "contrib", "own__stale_days"]]


def rule_rows(settings: Settings, decision_date: date, spec: dict) -> pd.DataFrame:
    """Scores of a rule-based champion for the decision date, shaped like ``score_rows``."""
    current = set(settings.tickers)
    tickers = [t for t in rules.universe(settings, spec["universe"]) if t not in settings.membership or t in current]
    if spec["rule"] == "multifactor":  # its ranks and market return use each past day's members, as in research
        tickers = rules.universe(settings, spec["universe"])
    panel = rules.price_panel(Store(settings.paths.db), tickers)
    if spec["rule"] == "div_capture":
        from .sources import yahoo_upcoming_dividends

        scores = rules.live_capture_scores(spec, panel, tickers, decision_date, yahoo_upcoming_dividends(tickers))
    else:
        row = rules.rule_scores(spec, panel, tickers, [pd.Timestamp(decision_date)],
                                membership=settings.membership).iloc[0]
        scores = {t: float(v) for t, v in row.items() if pd.notna(v)}
        if spec["rule"] == "div_runup":  # sell the session before an announced ex-date, as in the backtest
            from .sources import yahoo_upcoming_dividends

            due = [t for t, v in scores.items() if v > 0]
            scores = rules.live_runup_exit(scores, decision_date, yahoo_upcoming_dividends(due) if due else {})
    last_seen = panel.closes.apply(lambda c: c.last_valid_index())
    rows = pd.DataFrame({"date": pd.Timestamp(decision_date), "ticker": list(scores), "ml": list(scores.values())})
    rows["overlay"] = 0.0
    rows["score"] = rows["ml"]
    rows["contrib"] = [{} for _ in range(len(rows))]
    rows["own__stale_days"] = [(pd.Timestamp(decision_date) - last_seen[t]).days for t in rows["ticker"]]
    return rows


def _picks(settings: Settings, decision_date: date) -> dict | None:
    """내 종목 칸 (picks sleeve) for the live account; informational for the paper account, never blocks the signal."""
    from .picks import evaluate

    try:
        return evaluate(settings, decision_date)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"[:200], "share": 0.0, "rows": [], "weights": {}, "order": []}


def predict_today(settings: Settings, decision_date: str | date | None = None) -> dict:
    from .paper import load_book

    if isinstance(decision_date, str):
        decision_date = date.fromisoformat(decision_date)
    uni = settings.universe
    decision_date = decision_date or next_decision_date(tz=uni.get("timezone", "America/New_York"),
                                                        open_time=uni.get("open_time", "09:30"))
    current = load_current(settings) or run_adjust(settings)["coefficients"]
    rule = settings.cfg.get("_champion_rule")
    if rule:  # a rule-based champion trades its own universe (stocks and/or ETFs) without the model
        rows = rule_rows(settings, decision_date, rule)
        meta = {"trained_at": None, "train_end": None, "horizon": rules.horizon(rule)}
    else:
        model, meta = load_model(settings)
        rows = score_rows(settings, decision_date, model, current)
    params = strategy.Params.from_cfg(settings.cfg)
    news_exposure = float(current.get("exposure", 1.0))
    guard = defense.live_state(settings, decision_date)
    exposure = round(news_exposure * float(guard.get("multiplier", 1.0)), 4)
    book = load_book(settings)
    scores = {r.ticker: float(r.score) for r in rows.itertuples() if r.own__stale_days <= 7}
    params = params.for_universe(len(scores))
    sells, buys = strategy.decide(scores, book, params, exposure)
    # Preview the exact orders paper trading will place, priced at the last close (fills happen at the open).
    _, closes = adjusted_prices(Store(settings.paths.db), settings.tradeables)
    last = {t: float(v) for t, v in closes.ffill().iloc[-1].items() if pd.notna(v)} if not closes.empty else {}
    preview = copy.deepcopy(book)
    planned = strategy.execute(preview, sells, buys, last, params, str(decision_date), exposure)
    resized = {t["ticker"] for t in planned} - set(sells) - set(buys)
    order_list = [{"ticker": t["ticker"], "name": settings.stock_name(t["ticker"]), "side": t["side"],
                   "shares": t["shares"], "est_price": t["price"], "est_value": round(t["shares"] * t["price"], 2),
                   "kind": "청산" if t["ticker"] in sells else "신규" if t["ticker"] in buys else "비중조절"}
                  for t in planned]
    ranking = []
    names = {u["ticker"]: u.get("name") or u["ticker"] for u in settings.universe_rows + settings.etfs}
    for i, r in enumerate(rows.sort_values("score", ascending=False).itertuples()):
        action = ("매수" if r.ticker in buys else "매도" if r.ticker in sells else "비중조절" if r.ticker in resized
                  else "보유" if r.ticker in book.positions else "-")
        item = {"ticker": r.ticker, "name": names.get(r.ticker, r.ticker), "ml": round(float(r.ml), 5),
                "overlay": round(float(r.overlay), 5), "score": round(float(r.score), 5), "action": action}
        if i < 30 or action != "-":  # factor breakdown for the top 30 and anything held or traded (keeps ~500 rows small)
            item["contributions"] = {k: round(v, 5) for k, v in r.contrib.items()}
        ranking.append(item)
    signal = {
        "decision_date": str(decision_date), "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "market": uni.get("market", "us"), "currency": settings.currency,
        "session_open": f"{decision_date} {uni.get('open_time', '09:30')} ({uni.get('timezone', 'America/New_York')})",
        "model_trained_at": meta["trained_at"], "model_train_end": meta["train_end"],
        "horizon_days": meta["horizon"], "exposure": exposure, "news_exposure": news_exposure, "defense": guard,
        "risk_off": current["state"]["risk_off"],
        "coefficients_adjusted_at": current.get("last_adjusted_at"),
        "orders": {"sell": sells, "buy": buys, "resize": sorted(resized)}, "order_list": order_list,
        "target_weight": round(params.target_weight(exposure), 4), "fractional": params.fractional,
        "champion": settings.cfg.get("_champion_id"), "champion_kind": settings.cfg.get("_champion_kind"),
        "rule": rule,
        "ranking": ranking, "validation": read_gate(settings),
        "picks": _picks(settings, decision_date),
        "note": "모의매매용 신호입니다. 실제 주문은 사용자가 직접 판단해 증권사 앱에서 실행합니다.",
    }
    path = settings.paths.signals / f"{decision_date}.json"
    text = json.dumps(signal, ensure_ascii=False, indent=1)
    path.write_text(text, encoding="utf-8")
    (settings.paths.signals / "latest.json").write_text(text, encoding="utf-8")
    signal["path"] = str(path)
    return signal
