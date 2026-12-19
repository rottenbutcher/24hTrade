"""Representative coefficients.

1. Factor sensitivities (β): ridge regression of each stock's daily return on the daily moves of ~10
   factor series, aligned to the stock session they overlap ([timing].beta_shift). β = % daily return per 1σ factor move.
2. Composite indices (0-100): macro risk, rate pressure, global growth momentum, Korea flow.
3. Model family importance (from the last training report).
4. Literature style factors (``factors.py``): each current member's percentile on momentum, low risk, value
   stand-ins and the earnings-announcement proxy, for the app's 계수 tab.

These are the *base* coefficients learned from data. ``adjust.py`` layers the bounded, news-driven
factor outlook and multipliers on top and writes ``current.json``.
"""

from __future__ import annotations

import json
import logging
import math
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .config import Settings
from .factors import snapshot as style_snapshot
from .features import adjusted_ohlc, align_asof, load_values, read_stock, trading_calendar
from .store import Store

LOG = logging.getLogger(__name__)


def factor_move(values: pd.Series, kind: str) -> pd.Series:
    v = values.astype(float).dropna()
    if kind in ("rate",):
        return v.diff()
    return np.log(v.where(v > 0)).diff()


def map_to_sessions(moves: pd.Series, calendar: pd.DatetimeIndex, shift_days: int) -> pd.Series:
    """Assign each move dated d to the first trading session on/after d + shift; sum moves that share one."""
    moves = moves.dropna()
    if moves.empty:
        return pd.Series(0.0, index=calendar)
    target = moves.index + pd.Timedelta(days=shift_days)
    pos = calendar.searchsorted(target, side="left")
    ok = pos < len(calendar)
    mapped = pd.Series(moves.to_numpy()[ok], index=calendar[pos[ok]])
    return mapped.groupby(level=0).sum().reindex(calendar).fillna(0.0)


def factor_matrix(settings: Settings, store: Store, calendar: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    reg = settings.registry()
    cols, info = {}, {}
    for f in settings.cfg.get("factors", []):
        meta = reg[f["series"]]
        values = load_values(store, meta)
        if len(values) < 60:
            continue
        mv = factor_move(values, meta["kind"])
        cols[f["id"]] = map_to_sessions(mv, calendar, meta["beta_shift"])
        sigma = float(mv.tail(250).std())
        unit = "pp" if meta["kind"] == "rate" else "%"
        scale = 1.0 if unit == "pp" else 100.0
        chg20 = float(values.iloc[-1] - values.iloc[-21]) if meta["kind"] == "rate" else float(
            math.log(values.iloc[-1] / values.iloc[-21]))
        info[f["id"]] = {
            "label": f.get("label", f["id"]), "series": f["series"], "series_label": meta["label"],
            "unit": unit, "sigma_daily": round(sigma * scale, 4),
            "last_value": round(float(values.iloc[-1]), 4), "last_date": str(values.index[-1].date()),
            "chg20": round(chg20 * scale, 3),
            "trend_z": round(chg20 / (sigma * math.sqrt(20)), 3) if sigma > 0 else 0.0,
        }
    return pd.DataFrame(cols, index=calendar), info


def stock_returns(store: Store, ticker: str, calendar: pd.DatetimeIndex) -> pd.Series:
    raw = read_stock(store, ticker)
    if raw.empty:
        return pd.Series(dtype=float)
    a = adjusted_ohlc(raw)
    r = np.log(a["close"]).diff()
    return r.reindex(calendar)


def sensitivities(settings: Settings, store: Store, F: pd.DataFrame, window: int, alpha: float) -> dict:
    out = {}
    for s in settings.stocks:
        r = stock_returns(store, s["ticker"], F.index)
        df = F.join(r.rename("y")).dropna(subset=["y"]).tail(window)
        if len(df) < 60:
            continue
        model, resid, r2 = _ridge(df, list(F.columns), alpha)
        corr = {c: float(np.corrcoef(df[c], df["y"])[0, 1]) if df[c].std() > 0 else 0.0 for c in F.columns}
        out[s["ticker"]] = {
            "name": s.get("name", s["ticker"]), "sector": s.get("sector", ""),
            "betas": {c: round(float(b), 4) for c, b in zip(F.columns, model.coef_, strict=True)},
            "corr": {c: round(v, 3) for c, v in corr.items()},
            "r2": round(float(r2), 3), "resid_vol_daily_pct": round(float(resid.std()), 3),
            "obs": int(len(df)), "window_end": str(df.index[-1].date()),
        }
    return out


def _component(values: pd.Series, kind: str, transform: str) -> pd.Series:
    v = values.astype(float).dropna()
    if transform == "level_z":
        x = v
    elif transform == "ret20_z":
        x = np.log(v.where(v > 0)).diff(20)
    elif transform == "chg20_z":
        x = v.diff(20)
    else:
        raise ValueError(f"unknown transform {transform}")
    mean = x.rolling(750, min_periods=250).mean()
    std = x.rolling(750, min_periods=250).std()
    return ((x - mean) / std).clip(-4, 4)


def composites(settings: Settings, store: Store, calendar: pd.DatetimeIndex, keep_days: int = 1000) -> tuple[dict, pd.DataFrame]:
    reg = settings.registry()
    results, table = {}, {}
    for c in settings.cfg.get("composites", []):
        parts = []
        comp_info = []
        for comp in c["components"]:
            meta = reg[comp["series"]]
            values = load_values(store, meta)
            if len(values) < 300:
                continue
            z = _component(values, meta["kind"], comp["transform"]) * float(comp.get("sign", 1))
            aligned = align_asof(calendar, z.to_frame("z"), meta["lag"])["z"]
            parts.append(aligned.rename(comp["series"]))
            comp_info.append({"series": comp["series"], "label": meta["label"], "transform": comp["transform"],
                              "sign": comp.get("sign", 1)})
        if not parts:
            continue
        zf = pd.concat(parts, axis=1)
        raw = zf.mean(axis=1, skipna=True)
        sd = raw.std()
        score = pd.Series(100 * 0.5 * (1 + np.vectorize(math.erf)((raw / (sd if sd > 0 else 1)) / math.sqrt(2))),
                          index=raw.index)
        score = score.dropna()
        table[c["id"]] = score
        last_z = zf.dropna(how="all").iloc[-1]
        for ci in comp_info:
            ci["z"] = None if pd.isna(last_z.get(ci["series"])) else round(float(last_z[ci["series"]]), 3)
        results[c["id"]] = {
            "label": c.get("label", c["id"]), "description": c.get("description", ""),
            "value": round(float(score.iloc[-1]), 1), "as_of": str(score.index[-1].date()),
            "change_20d": round(float(score.iloc[-1] - score.iloc[-21]), 1) if len(score) > 21 else None,
            "components": comp_info,
        }
    hist = pd.DataFrame(table).tail(keep_days)
    return results, hist


def _ridge(df: pd.DataFrame, cols: list[str], alpha: float):
    """Ridge of the stock's daily % return on standardized factor moves (β = % per 1σ factor move)."""
    X = df[cols].to_numpy()
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = (X - X.mean(axis=0)) / sd
    y = df["y"].to_numpy() * 100  # percent
    # closed-form ridge with an unpenalized intercept (= sklearn Ridge on centered X); numpy only, so the
    # desktop exe, which leaves scikit-learn out, computes the same betas
    yc = y - y.mean()
    coef = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ yc)
    resid = yc - Xs @ coef
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else 0.0
    return SimpleNamespace(coef_=coef, intercept_=float(y.mean())), resid, r2


def beta_history(settings: Settings, ticker: str, step: int = 21, points: int = 30) -> dict | None:
    """How the stock's factor sensitivities moved: the same rolling ridge as base.json, re-fit every ``step``
    sessions over the factor moves kept in outputs/coefficients/factor_moves.csv (about 3 years)."""
    path = settings.paths.coefficients / "factor_moves.csv"
    if not path.exists():
        return None
    cfg = settings.cfg.get("coefficients", {})
    window, alpha = int(cfg.get("window_days", 250)), float(cfg.get("ridge_alpha", 5.0))
    F = pd.read_csv(path, index_col=0, parse_dates=True)
    r = stock_returns(Store(settings.paths.db), ticker, pd.DatetimeIndex(F.index))
    if r.empty:
        return None
    df = F.join(r.rename("y")).dropna(subset=["y"])
    cols = list(F.columns)
    ends = list(range(len(df), window - 1, -step))[:points][::-1]
    if not ends:
        return None
    dates, betas, r2s = [], {c: [] for c in cols}, []
    for e in ends:
        model, _, r2 = _ridge(df.iloc[e - window:e], cols, alpha)
        dates.append(str(df.index[e - 1].date()))
        for c, b in zip(cols, model.coef_, strict=True):
            betas[c].append(round(float(b), 4))
        r2s.append(round(float(r2), 3))
    return {"ticker": ticker, "dates": dates, "betas": betas, "r2": r2s, "window": window, "step": step}


def compute_base(settings: Settings, write: bool = True) -> dict:
    store = Store(settings.paths.db)
    cfg = settings.cfg.get("coefficients", {})
    calendar = trading_calendar(store, settings.tickers, settings.benchmark)
    F, finfo = factor_matrix(settings, store, calendar)
    sens = sensitivities(settings, store, F, int(cfg.get("window_days", 250)), float(cfg.get("ridge_alpha", 5.0)))
    comp, hist = composites(settings, store, calendar)
    try:  # numpy/pandas only, so the desktop exe (no scikit-learn) computes it too
        styles = style_snapshot(settings, store)
    except Exception as exc:  # style percentiles are informational: never block the coefficients
        LOG.warning("style factors unavailable: %s", exc)
        styles = None
    report_path = settings.paths.outputs / "reports" / "train_report.json"
    model_info = {}
    if report_path.exists():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        model_info = {
            "family_importance": rep.get("family_importance"),
            "ridge_family_weight": rep.get("ridge_family_weight"),
            "oos": rep.get("oos"), "created_at": rep.get("created_at"),
        }
    base = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "as_of": str(calendar.max().date()),
        "horizon_days": int(settings.cfg.get("dataset", {}).get("target_horizon", 5)),
        "overlay_lambda": float(cfg.get("overlay_lambda", 0.5)),
        "factors": finfo,
        "sensitivities": sens,
        "composites": comp,
        "styles": styles,
        "model": model_info,
    }
    if not write:
        return base
    out = settings.paths.coefficients
    out.mkdir(parents=True, exist_ok=True)
    (out / "base.json").write_text(json.dumps(base, ensure_ascii=False, indent=1), encoding="utf-8")
    hist.index.name = "date"
    hist.round(2).to_csv(out / "composites.csv")
    F.tail(750).round(6).to_csv(out / "factor_moves.csv")
    return base



def refresh_styles(settings: Settings) -> bool:
    """Update only the style-factor percentiles in base.json and current.json (daily; the rest is weekly)."""
    out = settings.paths.coefficients
    if not (out / "base.json").exists():
        return False
    try:
        styles = style_snapshot(settings, Store(settings.paths.db))
    except Exception as exc:  # informational only
        LOG.warning("style factors unavailable: %s", exc)
        return False
    for name in ("base.json", "current.json"):
        path = out / name
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            data["styles"] = styles
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return True

def load_base(settings: Settings) -> dict:
    path = settings.paths.coefficients / "base.json"
    if not path.exists():
        return compute_base(settings)
    return json.loads(path.read_text(encoding="utf-8"))
