"""Forecast model: gradient boosting + ridge blend, purged walk-forward validation, family importance.

The target is the ``target_horizon``-day forward log return from the next open. Validation folds are
expanding windows; the ``h`` trading days before each test block are purged from training so
overlapping labels cannot leak. Everything reported as performance is out-of-sample.

Options chosen by the research loop (all cheap, none adds a model to train):
- targets ``g{h}`` (cross-sectional Gaussian rank of the forward return) and ``s{h}`` (return relative to the
  day's mean per unit of the stock's own risk), which are robust to outliers and match what a top-k book needs;
- ``half_life``: exponential recency weights on training rows (markets drift; recent years count more);
- ``neutralize``: per day, strip the predictions' linear exposure to market beta and volatility so the ranking
  is not a disguised bet on high-beta names;
- ``smooth``: per stock, an exponential moving average of predictions over past sessions (less noise and
  turnover for multi-week horizons; uses past predictions only).
"""

from __future__ import annotations

import json
import logging
import time
import warnings
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from . import strategy
from .config import Settings
from .features import Dataset, adjusted_ohlc, build_dataset, is_core, read_stock, save_dataset
from .store import Store

LOG = logging.getLogger(__name__)
MODEL_FILE = "model.joblib"
META_FILE = "model_meta.json"


class BlendModel:
    def __init__(self, hgb_params: dict, ridge_alpha: float, blend_hgb: float, seed: int = 42):
        self.hgb_params = dict(hgb_params)
        self.ridge_alpha = float(ridge_alpha)
        self.blend_hgb = float(blend_hgb)
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None,
            scale: float = 1.0) -> BlendModel:
        """``scale`` converts predictions back to return units (for g/s targets), so thresholds and the news
        overlay mean the same thing whatever the target."""
        self.features = list(X.columns)
        self.scale = float(scale)
        Xv = X.to_numpy(dtype=np.float32)
        self.median = np.nanmedian(Xv, axis=0)
        self.median = np.where(np.isfinite(self.median), self.median, 0.0)
        Xi = np.where(np.isfinite(Xv), Xv, self.median)
        self.mu = Xi.mean(axis=0)
        self.sd = Xi.std(axis=0)
        self.sd[self.sd < 1e-9] = 1.0
        Xs = np.clip((Xi - self.mu) / self.sd, -6, 6)
        self.ridge = Ridge(alpha=self.ridge_alpha).fit(Xs, y, sample_weight=sample_weight) if self.blend_hgb < 1 else None
        self.hgb = (HistGradientBoostingRegressor(random_state=self.seed, **self.hgb_params).fit(
            Xv, y, sample_weight=sample_weight) if self.blend_hgb > 0 else None)
        return self

    def _hgb_predict(self, Xv: np.ndarray) -> np.ndarray:
        return self.hgb.predict(Xv) if self.hgb is not None else np.zeros(len(Xv))

    def _ridge_predict(self, Xv: np.ndarray) -> np.ndarray:
        if self.ridge is None:
            return np.zeros(len(Xv))
        Xi = np.where(np.isfinite(Xv), Xv, self.median)
        return self.ridge.predict(np.clip((Xi - self.mu) / self.sd, -6, 6))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xv = X[self.features].to_numpy(dtype=np.float32)
        raw = self.blend_hgb * self._hgb_predict(Xv) + (1 - self.blend_hgb) * self._ridge_predict(Xv)
        return raw * getattr(self, "scale", 1.0)

    def ridge_coefficients(self) -> pd.Series:
        if self.ridge is None:
            return pd.Series(0.0, index=self.features)
        return pd.Series(self.ridge.coef_, index=self.features)


# ── Feature sets and targets (chosen by the research loop, see research.py) ─────
SECTOR_RELATIVE = ("own__r5", "own__r20", "own__r60", "own__rel60")
FEATURE_SETS = ("all", "own", "own_rank", "core")


def own_columns(feature_cols: list[str]) -> list[str]:
    return [c for c in feature_cols if c.startswith("own__") and c != "own__stale_days"]


def add_derived(frame: pd.DataFrame, feature_cols: list[str], sectors: dict[str, str] | None = None) -> pd.DataFrame:
    """Frame plus the cross-sectional percentile rank of each own indicator per date (``__xr``) and, with sectors,
    sector-relative returns (``__sec``). Computed within each date, so no information from other dates."""
    own = [c for c in own_columns(feature_cols) if f"{c}__xr" not in frame]  # idempotent
    extra = {}
    if own:
        ranks = frame.groupby("date")[own].rank(pct=True)
        for c in own:
            extra[f"{c}__xr"] = ranks[c].astype("float32")
        del ranks
    if sectors:
        sec = frame["ticker"].map(sectors).fillna("기타")
        for c in SECTOR_RELATIVE:
            if c in frame and f"{c}__sec" not in frame:
                extra[f"{c}__sec"] = (frame[c] - frame.groupby([frame["date"], sec])[c].transform("mean")).astype("float32")
    if not extra:
        return frame
    return pd.concat([frame, pd.DataFrame(extra, index=frame.index)], axis=1)


def feature_columns(frame_cols, feature_cols: list[str], feature_set: str) -> list[str]:
    """Model columns of a feature set, given the columns present (derived ones only if ``add_derived`` ran).
    own: the stock's own technical indicators. own_rank: + cross-sectional ranks and sector-relative returns.
    core: own_rank + key market/macro series. all: every stored feature + ranks."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {feature_set}")
    own = own_columns(feature_cols)
    derived = [c for c in frame_cols if c.endswith("__xr") or c.endswith("__sec")]
    if feature_set == "own":
        return own
    if feature_set == "own_rank":
        return own + derived
    if feature_set == "core":
        return own + derived + [c for c in feature_cols if is_core(c)]
    return list(feature_cols) + derived


def feature_frame(frame: pd.DataFrame, feature_cols: list[str], feature_set: str = "all",
                  sectors: dict[str, str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Return (frame with any derived columns, model columns) for a feature set."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {feature_set}")
    if feature_set == "own" or (feature_set == "all" and not sectors):
        return frame, feature_columns(frame.columns, feature_cols, "own" if feature_set == "own" else "all")
    out = add_derived(frame, feature_cols, sectors)
    return out, feature_columns(out.columns, feature_cols, feature_set)


def target_horizon(target: str) -> int:
    return int(target[1:])


def target_values(frame: pd.DataFrame, target: str) -> pd.Series:
    """y{h}: raw forward log return · x{h}: minus the benchmark · d{h}: minus that day's cross-sectional mean ·
    g{h}: that day's Gaussian rank (normal quantile of the rank) · s{h}: d{h} per unit of the stock's 60-day risk."""
    kind, h = target[0], target_horizon(target)
    if kind in ("y", "x"):
        return frame[target]
    y = frame[f"y{h}"]
    by_day = y.groupby(frame["date"])
    if kind == "d":
        return y - by_day.transform("mean")
    if kind == "g":
        n = by_day.transform("count")
        return pd.Series(ndtri((by_day.rank() - 0.5) / n), index=frame.index).where(n >= 5)
    if kind == "s":
        risk = frame["own__vol60"].clip(lower=0.05) * np.sqrt(h / 252)
        return (y - by_day.transform("mean")) / risk
    raise ValueError(f"unknown target {target}")


def label_scale(frame: pd.DataFrame, target: str, y: pd.Series) -> float:
    """Return units per target unit: typical cross-sectional spread of d{h} over that of the target (1 for y/x/d)."""
    if target[0] not in ("g", "s"):
        return 1.0
    d = target_values(frame, f"d{target_horizon(target)}")
    sd_d, sd_y = d.groupby(frame["date"]).std().median(), y.groupby(frame["date"]).std().median()
    return float(sd_d / sd_y) if sd_y and np.isfinite(sd_d / sd_y) else 1.0


def recency_weights(dates: pd.Series, half_life: float) -> np.ndarray | None:
    """Exponential decay by age (in trading sessions, ~252 a year) relative to the newest training row."""
    if not half_life:
        return None
    age = (dates.max() - dates).dt.days.to_numpy(dtype=float) * (252 / 365.25)
    w = 0.5 ** (age / float(half_life))
    return w / w.mean()


RISK_COLS = ("own__beta120", "own__vol60")


def neutralize(frame: pd.DataFrame, pred: np.ndarray, proportion: float) -> np.ndarray:
    """Per day, remove ``proportion`` of the predictions' linear exposure to beta and volatility (level kept)."""
    out = np.asarray(pred, dtype=float).copy()
    cols = [c for c in RISK_COLS if c in frame]
    if not proportion or not cols:
        return out
    X_all = frame[cols].to_numpy(dtype=float)
    for idx in frame.groupby("date", sort=False).indices.values():
        p = out[idx]
        ok = np.isfinite(p)
        if ok.sum() < 8:
            continue
        X = X_all[idx][ok]
        with warnings.catch_warnings():  # a risk column can be empty on early dates
            warnings.simplefilter("ignore", RuntimeWarning)
            mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
        X = np.nan_to_num((X - mu) / np.where(sd > 1e-12, sd, 1.0))
        A = np.column_stack([np.ones(len(X)), X])
        coef = np.linalg.lstsq(A, p[ok], rcond=None)[0]
        out[idx[ok]] = p[ok] - proportion * (X @ coef[1:])
    return out


def smooth(frame: pd.DataFrame, pred: np.ndarray, span: int) -> np.ndarray:
    """Per stock, exponential moving average of the predictions over past sessions (no future values)."""
    if int(span) <= 1:
        return np.asarray(pred, dtype=float)
    s = pd.Series(np.asarray(pred, dtype=float), index=frame.index)
    order = frame.sort_values(["ticker", "date"]).index
    sm = s.loc[order].groupby(frame.loc[order, "ticker"]).transform(lambda x: x.ewm(span=int(span), min_periods=1).mean())
    return sm.reindex(frame.index).to_numpy()


def postprocess(frame: pd.DataFrame, pred: np.ndarray, neutral: float = 0.0, span: int = 1) -> np.ndarray:
    return smooth(frame, neutralize(frame, pred, neutral), span)


def every_nth_session(dates: pd.Series, n: int) -> np.ndarray:
    """True on every ``n``-th distinct date (counted over the dates given), for thinning overlapping labels."""
    if n <= 1:
        return np.ones(len(dates), dtype=bool)
    codes = pd.factorize(dates, sort=True)[0]
    return codes % n == 0


def fit_model(mc: dict, frame: pd.DataFrame, cols: list[str], target: str, y_all: pd.Series, mask) -> BlendModel:
    """Fit on ``frame[mask]`` with winsorised labels, recency weights and the target's return scale.
    ``mc["train_every"]`` > 1 keeps one session in n (5-/20-day labels of neighbouring days nearly coincide)."""
    mask = np.asarray(mask, dtype=bool)
    stride = int(mc.get("train_every", 1))
    if stride > 1:
        idx = np.flatnonzero(mask)
        keep = every_nth_session(frame["date"].to_numpy()[idx], stride)
        mask = np.zeros(len(frame), dtype=bool)
        mask[idx[keep]] = True
    y, _ = _winsor(y_all[mask].to_numpy(dtype=float), mc.get("winsorize", 0.01))
    w = recency_weights(frame.loc[mask, "date"], mc.get("half_life", 0))
    scale = label_scale(frame.loc[mask], target, y_all[mask])
    return BlendModel(mc["hgb"], mc["ridge_alpha"], mc["blend_hgb"]).fit(frame.loc[mask, cols], y, w, scale)


def sector_map(settings: Settings) -> dict[str, str]:
    return {s["ticker"]: s.get("sector") or "기타" for s in settings.universe_rows}


def member_frame(settings: Settings, index: pd.DatetimeIndex, tickers) -> pd.DataFrame:
    """Boolean date × ticker: was the stock an index member that day (tickers without dates: always)."""
    from .universe import member_mask

    members = settings.membership
    return pd.DataFrame({t: (member_mask(members[t], index).to_numpy() if t in members else True) for t in tickers},
                        index=index)


def _model_cfg(settings: Settings, quick: bool = False) -> dict:
    m = settings.cfg.get("model", {})
    hgb = dict(m.get("hgb", {}))
    if quick:
        hgb["max_iter"] = min(int(hgb.get("max_iter", 300)), 80)
    return {
        "hgb": hgb,
        "ridge_alpha": float(m.get("ridge_alpha", 30.0)),
        "blend_hgb": float(m.get("blend_hgb", 0.7)),
        "train_start": m.get("train_start", "2008-01-01"),
        "cv_folds": 3 if quick else int(m.get("cv_folds", 8)),
        "cv_test_days": int(m.get("cv_test_days", 126)),
        "winsorize": float(m.get("winsorize", 0.01)),
        "retrain_every_days": int(m.get("retrain_every_days", 7)),
        "target": str(m.get("target", "")),
        "features": str(m.get("features", "all")),
        "half_life": float(m.get("half_life", 0)),
        "neutralize": float(m.get("neutralize", 0.0)),
        "smooth": int(m.get("smooth", 1)),
        "train_every": int(m.get("train_every", 1)),
    }


def _winsor(y: np.ndarray, q: float) -> tuple[np.ndarray, tuple[float, float]]:
    lo, hi = np.nanquantile(y, [q, 1 - q])
    return np.clip(y, lo, hi), (float(lo), float(hi))


def daily_ic(frame: pd.DataFrame, pred_col: str, y_col: str, min_names: int = 5) -> pd.Series:
    def one(g):
        if len(g) < min_names or g[pred_col].nunique() < 2:
            return np.nan
        return g[pred_col].rank().corr(g[y_col].rank())

    return frame.groupby("date")[[pred_col, y_col]].apply(one).dropna()


def fold_metrics(frame: pd.DataFrame, pred_col: str, y_col: str) -> dict:
    ic = daily_ic(frame, pred_col, y_col)
    p, y = frame[pred_col].to_numpy(), frame[y_col].to_numpy()
    top = frame.assign(rk=frame.groupby("date")[pred_col].rank(ascending=False))
    spread = (top[top.rk <= 3].groupby("date")[y_col].mean() - top.groupby("date")[y_col].mean()).mean()
    return {
        "rows": int(len(frame)),
        "ic_mean": float(ic.mean()) if len(ic) else None,
        "ic_std": float(ic.std()) if len(ic) > 1 else None,
        "ic_tstat": float(ic.mean() / ic.std() * np.sqrt(len(ic))) if len(ic) > 1 and ic.std() > 0 else None,
        "ic_positive_days": float((ic > 0).mean()) if len(ic) else None,
        "pearson": float(np.corrcoef(p, y)[0, 1]) if len(p) > 2 else None,
        "hit_rate": float((np.sign(p) == np.sign(y)).mean()),
        "top3_spread": float(spread) if pd.notna(spread) else None,
    }


def prepare(ds: Dataset, mc: dict, sectors: dict[str, str] | None = None) -> tuple[pd.DataFrame, list[str], str]:
    """Dataset frame with the label in ``_y`` and the derived features of the configured feature set."""
    target = mc.get("target") or f"y{ds.meta['target_horizon']}"
    frame, cols = feature_frame(ds.frame, ds.feature_cols, mc.get("features", "all"), sectors)
    return frame.assign(_y=target_values(frame, target)), cols, target


def walk_forward(ds: Dataset, mc: dict, target: str | None = None, sectors: dict[str, str] | None = None,
                 ) -> tuple[pd.DataFrame, list[dict]]:
    if target:
        mc = {**mc, "target": target}
    full, cols, target = prepare(ds, mc, sectors)
    frame = full[(full["date"] >= pd.Timestamp(mc["train_start"])) & full["_y"].notna()]
    dates = np.array(sorted(frame["date"].unique()))
    h = target_horizon(target)
    n_test = mc["cv_test_days"]
    folds = []
    preds = []
    start = len(dates) - mc["cv_folds"] * n_test
    if start < 500:
        raise RuntimeError("검증 구간을 만들 만큼 데이터가 충분하지 않습니다.")
    for k in range(mc["cv_folds"]):
        i0, i1 = start + k * n_test, min(start + (k + 1) * n_test, len(dates))
        train_mask = frame["date"] < dates[i0 - h]
        test_mask = frame["date"].isin(dates[i0:i1])
        te = frame[test_mask]
        t0 = time.time()
        model = fit_model(mc, frame, cols, target, frame["_y"], train_mask)
        out = te[["date", "ticker", *[c for c in RISK_COLS if c in te]]].copy()
        out[target] = te["_y"].to_numpy()
        Xv = te[cols].to_numpy(dtype=np.float32)
        out["pred"] = model.predict(te[cols])
        out["pred_hgb"] = model._hgb_predict(Xv)
        out["pred_ridge"] = model._ridge_predict(Xv)
        out["fold"] = k
        out["pred"] = neutralize(out, out["pred"].to_numpy(), mc.get("neutralize", 0.0))
        preds.append(out)
        m = fold_metrics(out, "pred", target)
        m.update({"fold": k, "train_end": str(pd.Timestamp(dates[i0 - h - 1]).date()),
                  "test_start": str(pd.Timestamp(dates[i0]).date()), "test_end": str(pd.Timestamp(dates[i1 - 1]).date()),
                  "seconds": round(time.time() - t0, 1)})
        folds.append(m)
        LOG.info("fold %s IC %.4f", k, m["ic_mean"] or float("nan"))
        last_model, last_test = model, te.assign(**{target: te["_y"]})
    preds_df = pd.concat(preds, ignore_index=True)
    preds_df["pred"] = smooth(preds_df, preds_df["pred"].to_numpy(), mc.get("smooth", 1))
    preds_df = preds_df.drop(columns=[c for c in RISK_COLS if c in preds_df])
    folds[-1]["_model"] = last_model
    folds[-1]["_test"] = last_test
    folds[-1]["_cols"] = cols
    return preds_df, folds


def family_importance(model: BlendModel, test: pd.DataFrame, ds: Dataset, target: str, seed: int = 0,
                      cols: list[str] | None = None) -> dict:
    """Drop in out-of-sample daily IC when all features of one family are shuffled together."""
    rng = np.random.default_rng(seed)
    cols = cols or ds.feature_cols
    fam_of = {c: ds.families.get(c) or ("종목 자체 지표" if c.startswith("own__") else "기타") for c in cols}
    base_frame = test[["date", "ticker", target]].copy()
    base_frame["pred"] = model.predict(test[cols])
    base_ic = daily_ic(base_frame, "pred", target).mean()
    out = {}
    for fam in sorted(set(fam_of.values())):
        fcols = [c for c in cols if fam_of[c] == fam]
        X = test[cols].copy()
        perm = rng.permutation(len(X))
        X[fcols] = X[fcols].to_numpy()[perm]
        f = base_frame.copy()
        f["pred"] = model.predict(X)
        out[fam] = {"ic_drop": float(base_ic - daily_ic(f, "pred", target).mean()), "features": len(fcols)}
    return {"base_ic": float(base_ic), "families": dict(sorted(out.items(), key=lambda kv: -kv[1]["ic_drop"]))}


def adjusted_prices(store: Store, tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    opens, closes = {}, {}
    for t in tickers:
        raw = read_stock(store, t)
        if raw.empty:
            continue
        a = adjusted_ohlc(raw)
        opens[t], closes[t] = a["open"], a["close"]
    return pd.DataFrame(opens).sort_index(), pd.DataFrame(closes).sort_index()


def backtest(scores: pd.DataFrame, opens: pd.DataFrame, closes: pd.DataFrame, params: strategy.Params,
             exposure: pd.Series | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Daily simulation. ``scores``: index=decision date, columns=tickers."""
    book = strategy.Book(cash=params.capital)
    rows, trades = [], []
    for day in scores.index:
        if day not in opens.index:
            continue
        o = {t: float(v) for t, v in opens.loc[day].items() if pd.notna(v)}
        c = {t: float(v) for t, v in closes.loc[day].items() if pd.notna(v)}
        sc = {t: float(v) for t, v in scores.loc[day].items() if pd.notna(v) and t in o}
        ex = float(exposure.get(day, 1.0)) if exposure is not None else 1.0
        p = params.for_universe(len(sc))
        sells, buys = strategy.decide(sc, book, p, ex)
        trades += strategy.execute(book, sells, buys, o, p, str(day.date()), ex)
        strategy.end_of_day(book)
        rows.append({"date": day, "equity": book.equity(c), "cash": book.cash, "positions": len(book.positions)})
    eq = pd.DataFrame(rows).set_index("date")
    return eq, trades


def performance(equity: pd.Series) -> dict:
    if len(equity) < 2:
        return {}
    r = equity.pct_change().dropna()
    years = max(len(r) / 252, 1e-9)
    dd = equity / equity.cummax() - 1
    return {
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "cagr": float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1),
        "sharpe": float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else None,
        "max_drawdown": float(dd.min()),
        "days": int(len(r)),
    }


def validation_gate(oos: dict, strat: dict, bench: dict, cfg: dict) -> dict:
    """Minimum out-of-sample evidence before signals may be treated as more than an experiment."""
    rules = {
        "ic_mean": (oos.get("ic_mean") or 0) >= float(cfg.get("min_ic", 0.02)),
        "ic_tstat": (oos.get("ic_tstat") or 0) >= float(cfg.get("min_ic_tstat", 2.0)),
        "sharpe": (strat.get("sharpe") or -9) >= float(cfg.get("min_sharpe", 0.5)),
        "beats_equal_weight": (strat.get("sharpe") or -9) >= (bench.get("sharpe") or 0),
    }
    return {"passed": all(rules.values()), "rules": rules,
            "values": {"ic_mean": oos.get("ic_mean"), "ic_tstat": oos.get("ic_tstat"),
                       "sharpe": strat.get("sharpe"), "equal_weight_sharpe": bench.get("sharpe")}}


def read_gate(settings: Settings) -> dict:
    champ = settings.paths.outputs / "research" / "champion.json"
    if champ.exists():
        c = json.loads(champ.read_text(encoding="utf-8"))
        passed = c.get("kind") in ("model", "rule")
        reason = ("자동 연구에서 균등보유를 표본 외로 이긴 모델" if passed
                  else "표본 외에서 균등보유를 이긴 모델이 아직 없어 균등보유(기준선)로 운용 중")
        return {"passed": passed, "champion": c.get("id"), "kind": c.get("kind"), "reason": reason,
                "description": c.get("description"), "detail": c.get("reason"),
                "promoted_at": c.get("promoted_at"), "values": c.get("summary", {}), "rules": c.get("gate", {})}
    path = settings.paths.outputs / "reports" / "train_report.json"
    if not path.exists():
        return {"passed": False, "reason": "검증 리포트 없음 (stockai train 실행 필요)"}
    rep = json.loads(path.read_text(encoding="utf-8"))
    gate = rep.get("gate") or {"passed": False, "reason": "검증 없이 학습됨"}
    gate["report_created_at"] = rep.get("created_at")
    return gate


def train(settings: Settings, cv: bool = True, quick: bool = False) -> dict:
    mc = _model_cfg(settings, quick)
    ds = build_dataset(settings)
    save_dataset(settings, ds)
    sectors = sector_map(settings)
    full, cols, target = prepare(ds, mc, sectors)
    ds.frame = full  # same rows plus derived columns: drop the second copy (~1 GB for the S&P 500)
    report: dict = {"created_at": datetime.now(UTC).isoformat(timespec="seconds"), "target": target,
                    "features": len(cols), "feature_set": mc["features"], "rows": int(len(ds.frame)),
                    "quick": quick, "champion": settings.cfg.get("_champion_id")}
    reports_dir = settings.paths.outputs / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    if cv:
        preds, folds = walk_forward(ds, mc, sectors=sectors)
        last = folds[-1]
        imp = family_importance(last.pop("_model"), last.pop("_test"), ds, target, cols=last.pop("_cols"))
        report["folds"] = folds
        report["oos"] = fold_metrics(preds, "pred", target)
        report["oos_hgb"] = fold_metrics(preds, "pred_hgb", target)
        report["oos_ridge"] = fold_metrics(preds, "pred_ridge", target)
        report["family_importance"] = imp
        preds.to_csv(reports_dir / "cv_predictions.csv.gz", index=False)
        # Strategy backtest on out-of-sample predictions only.
        params = strategy.Params.from_cfg(settings.cfg)
        store = Store(settings.paths.db)
        opens, closes = adjusted_prices(store, settings.history_tickers)
        scores = preds.pivot_table(index="date", columns="ticker", values="pred")
        eq, trades = backtest(scores, opens, closes, params)
        bench = closes.reindex(eq.index)
        member = member_frame(settings, bench.index, bench.columns)
        ew = (bench.pct_change(fill_method=None).where(member).mean(axis=1).fillna(0) + 1).cumprod() * params.capital
        index_close = store.read_ohlcv(settings.benchmark)["close"].reindex(eq.index).ffill()
        eq["equal_weight"] = ew
        eq["benchmark"] = index_close / index_close.iloc[0] * params.capital
        eq.to_csv(reports_dir / "cv_equity.csv")
        pd.DataFrame(trades).to_csv(reports_dir / "cv_trades.csv", index=False)
        sells = [t for t in trades if t["side"] == "SELL"]
        report["gate"] = validation_gate(report["oos"], performance(eq["equity"]), performance(eq["equal_weight"]),
                                         settings.cfg.get("gate", {}))
        report["backtest"] = {
            "strategy": performance(eq["equity"]),
            "equal_weight": performance(eq["equal_weight"]),
            "benchmark": performance(eq["benchmark"]),
            "benchmark_id": settings.benchmark,
            "trades": len(trades),
            "win_rate": float(np.mean([t["pnl"] > 0 for t in sells])) if sells else None,
        }
    # Final model on all labelled rows (selected by mask: no copy of the frame).
    use = ((full["date"] >= pd.Timestamp(mc["train_start"])) & full["_y"].notna()).to_numpy()
    _, clip = _winsor(full.loc[use, "_y"].to_numpy(dtype=float), mc["winsorize"])
    model = fit_model(mc, full, cols, target, full["_y"], use)
    frame = full.loc[use, ["date"]]
    coefs = model.ridge_coefficients()
    families = {c: ds.families.get(c) or ("종목 자체 지표" if c.startswith("own__") else "기타") for c in cols}
    fam_ridge = coefs.abs().groupby(pd.Series(families)).sum().sort_values(ascending=False)
    report["ridge_top"] = {k: float(v) for k, v in coefs.reindex(coefs.abs().sort_values(ascending=False).index)[:20].items()}
    report["ridge_family_weight"] = {k: float(v / fam_ridge.sum()) for k, v in fam_ridge.items()}
    meta = {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "train_start": str(frame["date"].min().date()), "train_end": str(frame["date"].max().date()),
        "target": target, "horizon": target_horizon(target), "rows": int(len(frame)),
        "features": cols, "feature_set": mc["features"], "families": families, "winsor": clip, "quick": quick,
        "half_life": mc["half_life"], "neutralize": mc["neutralize"], "smooth": mc["smooth"], "scale": model.scale,
        "champion": settings.cfg.get("_champion_id"), "universe": universe_signature(settings),
    }
    settings.paths.models.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, settings.paths.models / MODEL_FILE, compress=3)
    (settings.paths.models / META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    if not cv:  # keep the last validation verdict when retraining without CV
        prev = reports_dir / "train_report.json"
        if prev.exists():
            old = json.loads(prev.read_text(encoding="utf-8"))
            for key in ("folds", "oos", "oos_hgb", "oos_ridge", "family_importance", "backtest", "gate"):
                if key in old:
                    report[key] = old[key]
            report["validated_at"] = old.get("validated_at", old.get("created_at"))
    else:
        report["validated_at"] = report["created_at"]
    (reports_dir / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str),
                                                   encoding="utf-8")
    summary = {"target": target, "rows": report["rows"], "features": report["features"],
               "train_end": meta["train_end"]}
    if cv:
        summary.update({"oos_ic": report["oos"]["ic_mean"], "oos_hit_rate": report["oos"]["hit_rate"],
                        "backtest": report["backtest"], "gate": report["gate"]})
    return {"summary": summary, "report": report, "model": model, "dataset": ds}


def load_model(settings: Settings) -> tuple[BlendModel, dict]:
    model = joblib.load(settings.paths.models / MODEL_FILE)
    meta = json.loads((settings.paths.models / META_FILE).read_text(encoding="utf-8"))
    return model, meta


def universe_signature(settings: Settings) -> str:
    """Changes when the stock list or the stored macro columns change (the model must then be retrained)."""
    macro = settings.cfg.get("dataset", {}).get("macro", "all")
    return f"{len(settings.history_tickers)}:{settings.history_tickers[:1]}:{macro}"


def ensure_model(settings: Settings) -> bool:
    """Retrain (without CV) if the model is missing or older than ``retrain_every_days``."""
    meta_path = settings.paths.models / META_FILE
    days = _model_cfg(settings)["retrain_every_days"]
    if meta_path.exists() and (settings.paths.models / MODEL_FILE).exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        age = datetime.now(UTC) - datetime.fromisoformat(meta["trained_at"])
        same_champion = meta.get("champion") == settings.cfg.get("_champion_id")
        same_universe = meta.get("universe") == universe_signature(settings)
        if age.days < days and set(meta["features"]) and same_champion and same_universe:
            return False
    train(settings, cv=False)
    return True
