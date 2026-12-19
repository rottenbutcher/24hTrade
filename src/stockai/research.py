"""Self-improving research loop (champion / challenger). Runs weekly in GitHub Actions; `stockai research`.

Every run:
1. builds the dataset once and lays out a fixed calendar: the *search window* is the ``folds × test_days``
   sessions before the *holdout*, which is the last ``holdout_days`` sessions;
2. re-scores the current champion and the equal-weight baseline (hold every stock in the universe equally);
3. tries new candidates within a time budget. A candidate = model spec (target, feature set, model and its
   hyper-parameters) × portfolio rule (number of stocks, exit rule, rebalancing). Model predictions come from purged
   walk-forward training (the label horizon before each test block is removed from training), then each portfolio
   rule is backtested with costs against the equal-weight book;
4. counts every variant ever tried and corrects the best one for multiple testing with the deflated Sharpe ratio
   (Bailey & López de Prado) on its returns *over* equal weight;
5. promotes a challenger only if it stays significant after that correction, beats equal weight with a tolerable
   drawdown in the search window, AND beats both equal weight and the champion on the holdout it was never tuned on;
6. demotes a champion that stops working (weekly re-validation, or live paper trading lagging equal weight)
   back to the equal-weight baseline.

The champion is written to ``outputs/research/champion.json``; config.load() applies its overrides, so training,
signals and paper trading follow it without further changes. No result is ever adopted on in-sample evidence, and
no rule here can promise a profit: the loop only keeps the most defensible option given the data so far.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import defense, rules, strategy
from .config import Settings
from .features import build_dataset
from .model import (
    FEATURE_SETS,
    RISK_COLS,
    add_derived,
    adjusted_prices,
    backtest,
    daily_ic,
    feature_columns,
    fit_model,
    member_frame,
    performance,
    postprocess,
    sector_map,
    target_horizon,
    target_values,
)
from .store import Store

LOG = logging.getLogger(__name__)

DEFAULTS = {
    "minutes": 40,             # time budget for new candidates per run
    "folds": 5,                # search window = folds × test_days sessions (model refit once per block)
    "test_days": 252,
    "holdout_days": 252,       # locked final year, used once per run for the single best challenger
    "train_every": 3,          # train on every 3rd session (5-/20-day labels overlap heavily anyway)
    "min_dsr": 0.90,           # deflated Sharpe probability of beating equal weight
    "min_ir": 0.30,            # annualised information ratio vs equal weight in the search window
    "max_dd_gap": 0.10,        # max drawdown may be at most 10 %p worse than equal weight's
    "demote_holdout_lag": 0.05,  # champion lagging equal weight by > 5 % on the holdout → demote
    "live_min_days": 40,       # live paper check: after 40 sessions ...
    "live_max_lag": 0.08,      # ... lagging equal weight by > 8 % → demote
    "leaderboard_size": 40,
    "min_train_days": 750,     # sessions of history required before the first search block
    "screen_blocks": 2,        # successive halving: new candidates first run on the last 2 search blocks ...
    "screen_quantile": 0.5,    # ... and get the full window only if their IC > 0 and IR beats this share of peers
}

MODEL_SPACE = {
    "target": ["y5", "x5", "d5", "g5", "s5", "y20", "x20", "d20", "g20", "s20"],
    "features": ["own", "own_rank", "core", "all"],
    "blend_hgb": [0.0, 0.3, 0.5, 0.7, 1.0],
    "ridge_alpha": [3.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
    "learning_rate": [0.02, 0.04, 0.08],
    "max_iter": [100, 200, 300],
    "max_leaf_nodes": [7, 15, 31],
    "min_samples_leaf": [200, 500, 1000, 2000],
    "l2_regularization": [0.0, 1.0, 5.0],
    "max_features": [0.3, 0.5, 1.0],
    "half_life": [0, 504, 1260],          # recency weighting of training rows (sessions; 0 = none)
    "neutralize": [0.0, 0.5, 1.0],        # share of beta/volatility exposure removed from predictions
    "smooth": [1, 5, 10, 20],             # EMA span of each stock's predictions (sessions; 1 = none)
}
MODEL_DEFAULTS = {"half_life": 0, "neutralize": 0.0, "smooth": 1}  # what older specs meant
HGB_KEYS = ("learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization", "max_features")
NO = strategy.NO_LIMIT


# ── Specs ────────────────────────────────────────────────────────────────────
def spec_id(obj: dict) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:8]


def normalize_model(spec: dict) -> dict:
    return {**MODEL_DEFAULTS, **spec}


def _flat_model(target: str, features: str, blend: float, alpha: float, hgb: dict, **extra) -> dict:
    spec = {"target": target, "features": features, "blend_hgb": float(blend), "ridge_alpha": float(alpha)}
    for k in HGB_KEYS:
        spec[k] = hgb.get(k, MODEL_SPACE[k][1])
    return normalize_model({**spec, **extra})


def legacy_model(base: dict) -> dict:
    m = base.get("model", {})
    h = int(base.get("dataset", {}).get("target_horizon", 5))
    return _flat_model(m.get("target") or f"y{h}", m.get("features", "all"), m.get("blend_hgb", 0.7),
                       m.get("ridge_alpha", 30.0), m.get("hgb", {}))


def legacy_portfolio(base: dict) -> dict:
    s = base.get("strategy", {})
    return {"max_positions": int(s.get("max_positions", 5)), "entry_threshold": float(s.get("entry_threshold", 0.004)),
            "exit_threshold": float(s.get("exit_threshold", 0.0)), "max_hold_days": int(s.get("max_hold_days", 10)),
            "rank_exit": int(s.get("rank_exit", 0)), "rebalance_band": float(s.get("rebalance_band", 0.0))}


def equal_weight_portfolio(n: int = 0) -> dict:
    """Equal weight over every stock with a score (index members that day) when n = 0."""
    return {"max_positions": n, "entry_threshold": -NO, "exit_threshold": -NO, "max_hold_days": int(NO),
            "rank_exit": 0, "rebalance_band": 0.5}


def _rank(k: int, exit_mult: float, hold: int = int(NO), band: float = 0.5) -> dict:
    return {"max_positions": k, "entry_threshold": -NO, "exit_threshold": -NO, "max_hold_days": hold,
            "rank_exit": int(round(k * exit_mult)) if exit_mult else 0, "rebalance_band": band}


def portfolio_grid(base: dict, n: int) -> list[dict]:
    grid = [legacy_portfolio(base), _rank(3, 2), _rank(5, 2), _rank(5, 1.6, band=0.0), _rank(8, 2), _rank(10, 2),
            _rank(10, 1.5, hold=20, band=0.0), _rank(15, 1.7), _rank(20, 1.5),
            {"max_positions": 10, "entry_threshold": 0.0, "exit_threshold": -0.002, "max_hold_days": 20,
             "rank_exit": 0, "rebalance_band": 0.5}]
    out, seen = [], set()
    for p in grid:
        p = {**p, "max_positions": min(p["max_positions"], n), "rank_exit": min(p["rank_exit"], n)}
        if p["max_positions"] < n and spec_id(p) not in seen:
            seen.add(spec_id(p))
            out.append(p)
    return out


def seed_models(base: dict) -> list[dict]:
    h = {"learning_rate": 0.04, "max_iter": 200, "max_leaf_nodes": 15, "min_samples_leaf": 1000,
         "l2_regularization": 1.0, "max_features": 0.5}
    return [
        legacy_model(base),
        _flat_model("d5", "own_rank", 0.0, 100.0, h),
        _flat_model("d5", "own_rank", 1.0, 30.0, h),
        _flat_model("d20", "own_rank", 0.5, 100.0, h),
        _flat_model("d20", "core", 1.0, 30.0, {**h, "min_samples_leaf": 2000}),
        _flat_model("x20", "own", 0.0, 300.0, h),
        _flat_model("d5", "core", 0.7, 100.0, h),
        _flat_model("x5", "own_rank", 1.0, 30.0, {**h, "max_leaf_nodes": 7}),
        # rank / risk-adjusted targets, recency weighting, beta-neutral and smoothed predictions
        _flat_model("g20", "own_rank", 0.0, 100.0, h, smooth=10, neutralize=0.5),
        _flat_model("s20", "own", 0.0, 300.0, h, smooth=5),
        _flat_model("g20", "own_rank", 1.0, 30.0, {**h, "min_samples_leaf": 2000}, smooth=10, half_life=1260),
        _flat_model("g5", "own_rank", 0.5, 100.0, h, smooth=5, neutralize=1.0),
        _flat_model("g20", "core", 0.5, 100.0, {**h, "min_samples_leaf": 2000}, smooth=10, half_life=504,
                    neutralize=0.5),
    ]


def mutate(spec: dict, rng: random.Random) -> dict:
    spec = normalize_model(spec)
    out = dict(spec)
    for key in rng.sample(list(MODEL_SPACE), k=rng.choice([1, 2, 2, 3])):
        choices = [v for v in MODEL_SPACE[key] if v != spec.get(key)]
        out[key] = rng.choice(choices)
    return out


def random_model(rng: random.Random) -> dict:
    return {k: rng.choice(v) for k, v in MODEL_SPACE.items()}


FEATURE_WIDTH = {"own": 25, "own_rank": 54, "core": 110, "all": 460}  # approx. model columns per feature set


def cost_units(spec: dict) -> float:
    """Relative training cost (columns × boosting rounds); calibrated to seconds after the first model."""
    width = FEATURE_WIDTH.get(spec["features"], 450)
    rounds = spec["max_iter"] * (1.0 if spec["max_features"] >= 1 else 0.6 + 0.4 * spec["max_features"])
    return width * ((rounds if spec["blend_hgb"] > 0 else 0) + 8)


def model_overrides(spec: dict) -> dict:
    spec = normalize_model(spec)
    return {"model": {"target": spec["target"], "features": spec["features"], "blend_hgb": spec["blend_hgb"],
                      "ridge_alpha": spec["ridge_alpha"], "hgb": {k: spec[k] for k in HGB_KEYS},
                      **{k: spec[k] for k in MODEL_DEFAULTS}},
            "dataset": {"target_horizon": target_horizon(spec["target"])}}


def describe(model: dict | None, port: dict, rule: dict | None = None) -> str:
    if rule is not None:
        return rules.describe_rule(rule, port)
    if model is None:
        n = port["max_positions"]
        return f"균등보유 {n}종목" if n else "균등보유 (그날 지수 구성종목 전부)"
    kind = {0.0: "릿지", 1.0: "부스팅"}.get(model["blend_hgb"], f"혼합({model['blend_hgb']:.1f})")
    m = normalize_model(model)
    tags = ([f"베타중립 {m['neutralize']:.0%}"] if m["neutralize"] else []) + (
        [f"{m['smooth']}일 평활"] if m["smooth"] > 1 else []) + (
        [f"최근 {m['half_life'] / 252:.0f}년 가중"] if m["half_life"] else [])
    kind += "".join(f"·{t}" for t in tags)
    exits = (f"순위 {port['rank_exit']}위 밖 매도" if port["rank_exit"] else
             f"점수 {port['exit_threshold']:+.3f} 이하·{port['max_hold_days']}일 보유 후 매도"
             if port["max_hold_days"] < NO else "점수 기준 매도")
    return (f"{model['target']}·{model['features']}·{kind} → 상위 {port['max_positions']}종목, {exits}"
            + (", 비중 재조정" if port["rebalance_band"] else ""))


# ── Persistence ──────────────────────────────────────────────────────────────
def _dir(settings: Settings) -> Path:
    d = settings.paths.outputs / "research"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _write(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def load_champion(settings: Settings) -> dict | None:
    return _read(_dir(settings) / "champion.json", None)


def _log_event(settings: Settings, event: dict) -> None:
    with (_dir(settings) / "history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"at": datetime.now(UTC).isoformat(timespec="seconds"), **event},
                            ensure_ascii=False, default=float) + "\n")


def research_cfg(settings: Settings) -> dict:
    return {**DEFAULTS, **settings.cfg.get("research", {})}


def base_cfg(settings: Settings) -> dict:
    """config.toml as written (without champion overrides)."""
    cfg = copy.deepcopy(settings.cfg)
    for k, v in cfg.pop("_base", {}).items():
        cfg[k] = v
    return cfg


# ── Statistics ───────────────────────────────────────────────────────────────
def deflated_sharpe(sr: float, days: int, skew: float, kurt: float, n_trials: int, sr_var: float) -> float:
    """Probability that the true per-period Sharpe exceeds the best Sharpe expected from ``n_trials`` unskilled
    trials with cross-trial variance ``sr_var``. ``kurt`` is non-excess kurtosis (3 for a normal)."""
    if days < 3 or not math.isfinite(sr):
        return 0.0
    sr0 = 0.0
    if n_trials > 1 and sr_var > 0:
        emc = 0.5772156649
        sr0 = math.sqrt(sr_var) * ((1 - emc) * norm.ppf(1 - 1 / n_trials) + emc * norm.ppf(1 - 1 / (n_trials * math.e)))
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr * sr))
    return float(norm.cdf((sr - sr0) * math.sqrt(days - 1) / denom))


def book_metrics(equity: pd.Series, ew_ret: pd.Series, trades: int) -> dict:
    r = equity.pct_change().dropna()
    ew = ew_ret.reindex(r.index).fillna(0.0)
    active = r - ew
    sd = float(active.std())
    ew_eq = (1 + ew).cumprod()
    perf = performance(equity)
    ew_perf = performance(pd.concat([pd.Series([1.0], index=[equity.index[0]]), ew_eq]))
    return {
        **{k: perf.get(k) for k in ("total_return", "cagr", "sharpe", "max_drawdown", "days")},
        "ew_total_return": ew_perf.get("total_return"), "ew_cagr": ew_perf.get("cagr"),
        "ew_sharpe": ew_perf.get("sharpe"), "ew_max_drawdown": ew_perf.get("max_drawdown"),
        "active_return": float((1 + r).prod() / (1 + ew).prod() - 1) if len(r) else 0.0,
        "ir": float(active.mean() / sd * math.sqrt(252)) if sd > 0 else 0.0,
        "sr_period": float(active.mean() / sd) if sd > 0 else 0.0,
        "skew": float(active.skew()) if len(active) > 3 else 0.0,
        "kurt": float(active.kurt() + 3) if len(active) > 3 else 3.0,
        "trades": int(trades),
    }


# ── Evaluation ───────────────────────────────────────────────────────────────
class Lab:
    """Dataset, prices and calendar shared by every evaluation in one run."""

    def __init__(self, settings: Settings, rc: dict):
        self.settings, self.rc = settings, rc
        self.base = base_cfg(settings)
        self.params = strategy.Params.from_cfg(self.base)
        t0 = time.time()
        self.ds = build_dataset(settings)
        store = Store(settings.paths.db)
        etfs = [e["ticker"] for e in settings.etfs]
        self.panel = rules.price_panel(store, list(dict.fromkeys(settings.history_tickers + etfs)))
        self.opens, self.closes = self.panel.opens, self.panel.closes
        self.stock_cols = [t for t in settings.history_tickers if t in self.closes.columns]
        # Equal weight over the stocks that were index members on each day (point in time).
        self.member = member_frame(settings, self.closes.index, self.stock_cols)
        self.ew_ret = (self.closes[self.stock_cols].pct_change(fill_method=None).where(self.member)
                       .mean(axis=1).fillna(0.0))
        self.sectors = sector_map(settings)
        self.ds.frame = add_derived(self.ds.frame, self.ds.feature_cols, self.sectors)
        self.train_start = pd.Timestamp(self.base.get("model", {}).get("train_start", "2008-01-01"))
        self.winsor = float(self.base.get("model", {}).get("winsorize", 0.01))
        dates = pd.DatetimeIndex(sorted(self.ds.frame["date"].unique()))
        self.dates = dates[dates.isin(self.opens.index)]
        n, td = len(self.dates), int(rc["test_days"])
        self.hold0 = n - int(rc["holdout_days"])
        s0 = self.hold0 - int(rc["folds"]) * td
        if s0 < int(rc["min_train_days"]):
            raise RuntimeError("연구용 검증 구간을 만들 데이터가 부족합니다.")
        self.search_blocks = [(s0 + k * td, s0 + (k + 1) * td) for k in range(int(rc["folds"]))]
        half = (n - self.hold0) // 2
        self.holdout_blocks = [(self.hold0, self.hold0 + half), (self.hold0 + half, n)]
        self._preds: dict[tuple, pd.DataFrame] = {}  # per-block predictions of the spec being evaluated
        self.fit_seconds, self.blocks_fitted = 0.0, 0
        self.n_stocks = len(self.stock_cols)
        LOG.info("lab ready in %.0fs: %s sessions, search %s..%s, holdout %s..%s", time.time() - t0, n,
                 self.dates[s0].date(), self.dates[self.hold0 - 1].date(), self.dates[self.hold0].date(),
                 self.dates[-1].date())

    def window(self, blocks) -> tuple[pd.Timestamp, pd.Timestamp]:
        return self.dates[blocks[0][0]], self.dates[blocks[-1][1] - 1]

    def frame(self, features: str) -> tuple[pd.DataFrame, list[str]]:
        """One shared frame (with ranks and sector-relative columns added once); feature sets pick columns."""
        return self.ds.frame, feature_columns(self.ds.frame.columns, self.ds.feature_cols, features)

    def predict(self, spec: dict, blocks) -> pd.DataFrame:
        """Out-of-sample predictions over ``blocks`` (one refit per block, purged by the label horizon)."""
        spec = normalize_model(spec)
        frame, cols = self.frame(spec["features"])
        target, h = spec["target"], target_horizon(spec["target"])
        y_all = target_values(frame, target)
        label = target_values(frame, f"d{h}")  # IC always against the relative return, comparable across targets
        mc = {"hgb": {k: spec[k] for k in HGB_KEYS}, "ridge_alpha": spec["ridge_alpha"],
              "blend_hgb": spec["blend_hgb"], "winsorize": self.winsor, "half_life": spec["half_life"]}
        train_days = self.dates[:: int(self.rc["train_every"])]
        sid = spec_id(spec)
        if any(k[0] != sid for k in self._preds):
            self._preds = {}
        risk = [c for c in RISK_COLS if c in frame]
        outs = []
        for i0, i1 in blocks:
            key = (sid, i0, i1)
            if key not in self._preds:
                t0 = time.time()
                m = ((frame["date"] >= self.train_start) & (frame["date"] < self.dates[i0 - h]) & y_all.notna()
                     & frame["date"].isin(train_days))
                model = fit_model(mc, frame, cols, target, y_all, m)
                te = frame["date"].isin(self.dates[i0:i1])
                out = frame.loc[te, ["date", "ticker", *risk]].copy()
                out["pred"] = model.predict(frame.loc[te, cols])
                out["label"] = label[te].to_numpy()
                self._preds[key] = out
                self.fit_seconds += time.time() - t0
                self.blocks_fitted += 1
            outs.append(self._preds[key])
        out = pd.concat(outs, ignore_index=True)
        out["pred"] = postprocess(out, out["pred"].to_numpy(), spec["neutralize"], spec["smooth"])
        return out.drop(columns=risk)

    def run_portfolio(self, scores: pd.DataFrame, port: dict, exposure: pd.Series | None = None) -> dict:
        params = copy.copy(self.params)
        for k, v in port.items():
            setattr(params, k, type(getattr(params, k))(v))
        params.fractional = True
        eq, trades = backtest(scores, self.opens, self.closes, params, exposure)
        return book_metrics(eq["equity"], self.ew_ret, len(trades))

    def equal_weight(self, blocks, defended: bool = False) -> dict:
        """Equal weight over the stocks; ``defended`` applies the downtrend defense ([defense] settings)."""
        lo, hi = self.window(blocks)
        idx = self.closes.index[(self.closes.index >= lo) & (self.closes.index <= hi)]
        held = self.closes.loc[idx, self.stock_cols].notna() & self.member.loc[idx]
        scores = held.astype(float).where(lambda x: x > 0)
        expo = None
        if defended:
            dc = {**defense.defense_cfg(self.settings), "enabled": True}
            close = self.closes[dc["benchmark"]].dropna() if dc["benchmark"] in self.closes.columns else None
            expo = defense.session_multipliers(close, idx, dc)
        return self.run_portfolio(scores * 0.0, equal_weight_portfolio(0), expo)


    def buy_and_hold(self, ticker: str, blocks) -> dict | None:
        """Plain buy-and-hold of one symbol (after-tax total return) over ``blocks``, e.g. SPY."""
        if ticker not in self.closes.columns:
            return None
        lo, hi = self.window(blocks)
        c = self.closes[ticker]
        c = c[(c.index >= lo) & (c.index <= hi)].dropna()
        return performance(c / c.iloc[0]) if len(c) > 2 else None

    def block_dates(self, blocks) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(np.concatenate([self.dates[i0:i1] for i0, i1 in blocks]))


def _scores(preds: pd.DataFrame) -> pd.DataFrame:
    return preds.pivot_table(index="date", columns="ticker", values="pred")


def evaluate_model(lab: Lab, spec: dict, ports: list[dict], blocks, timing: dict | None = None,
                   ) -> tuple[list[dict], float | None]:
    t0 = time.time()
    lab.frame(spec["features"])  # building a feature set is a one-off cost, kept out of the fit timing
    t1 = time.time()
    preds = lab.predict(spec, blocks)
    t2 = time.time()
    ic = daily_ic(preds.dropna(subset=["label"]), "pred", "label")
    scores = _scores(preds)
    out = []
    for port in ports:
        m = lab.run_portfolio(scores, port)
        out.append({"model": spec, "portfolio": port, "metrics": m})
    if timing is not None:
        timing.update({"frame": t1 - t0, "fit": t2 - t1, "rest": time.time() - t2})
    return out, float(ic.mean()) if len(ic) else None


def evaluate_rule(lab: Lab, spec: dict, ports: list[dict], blocks) -> tuple[list[dict], float | None]:
    scores = rules.member_scores(rules.rule_scores(spec, lab.panel, rules.universe(lab.settings, spec["universe"]),
                                                   lab.block_dates(blocks), membership=lab.settings.membership),
                                 lab.settings.membership)
    ic = rules.rule_ic(scores, lab.panel, rules.horizon(spec))
    return [{"model": None, "rule": spec, "portfolio": p, "metrics": lab.run_portfolio(scores, p)} for p in ports], ic


def evaluate(lab: Lab, cand: dict, blocks) -> dict:
    """Metrics of one champion/challenger (model or rule, with its portfolio) over ``blocks``."""
    if cand.get("rule"):
        rows, _ = evaluate_rule(lab, cand["rule"], [cand["portfolio"]], blocks)
    else:
        rows, _ = evaluate_model(lab, cand["model"], [cand["portfolio"]], blocks)
    return rows[0]["metrics"]


def row_id(r: dict) -> str:
    if r.get("rule"):
        return f"r-{spec_id({'r': r['rule'], 'p': r['portfolio']})}"
    return f"m-{spec_id({'m': r['model'], 'p': r['portfolio']})}"


# ── Run ──────────────────────────────────────────────────────────────────────
def _champion_record(kind: str, model: dict | None, port: dict, search: dict, hold: dict | None, reason: str,
                     gate: dict | None = None, dsr: float | None = None, rule: dict | None = None) -> dict:
    overrides = {"strategy": {**port, "fractional": True}}
    if model is not None:
        overrides.update(model_overrides(model))
    ident = "equal-weight" if kind == "equal_weight" else row_id({"model": model, "rule": rule, "portfolio": port})
    return {
        "id": ident, "kind": kind, "description": describe(model, port, rule), "model": model, "rule": rule,
        "portfolio": port,
        "promoted_at": datetime.now(UTC).isoformat(timespec="seconds"), "reason": reason, "overrides": overrides,
        "search": search, "holdout": hold, "dsr": dsr, "gate": gate or {},
        "summary": {"search_cagr": search.get("cagr"), "search_ew_cagr": search.get("ew_cagr"),
                    "search_ir": search.get("ir"), "holdout_active_return": (hold or {}).get("active_return"),
                    "dsr": dsr},
    }


def gate_rules(cand: dict, ew_search: dict, champ_hold_ir: float, rc: dict) -> dict:
    s, h = cand["metrics"], cand.get("holdout") or {}
    return {
        "significant_after_trials": (cand.get("dsr") or 0) >= rc["min_dsr"],
        "ranking_skill": (cand.get("ic") or 0) > 0,  # returns must come from ranking skill, not one lucky bet
        "information_ratio": (s.get("ir") or 0) >= rc["min_ir"],
        "beats_equal_weight": (s.get("cagr") or -9) > (ew_search.get("cagr") or 0),
        "drawdown_ok": (s.get("max_drawdown") or -9) >= (ew_search.get("max_drawdown") or 0) - rc["max_dd_gap"],
        "holdout_beats_equal_weight": (h.get("active_return") or -9) > 0,
        "holdout_beats_champion": (h.get("ir") if h else -9) > champ_hold_ir,
    }


def run(settings: Settings, minutes: float | None = None, max_models: int | None = None, seed: int | None = None) -> dict:
    rc = research_cfg(settings)
    budget = 60 * float(minutes if minutes is not None else rc["minutes"])
    out_dir = _dir(settings)
    state = _read(out_dir / "state.json", {"n_trials": 0, "sr_sum": 0.0, "sr_sumsq": 0.0, "holdout_looks": 0,
                                           "runs": 0, "tried_models": []})
    board: list[dict] = _read(out_dir / "leaderboard.json", [])
    lab = Lab(settings, rc)
    t_start = time.time()
    rng = random.Random(seed if seed is not None else int(time.time()))

    ew_search = lab.equal_weight(lab.search_blocks)
    ew_hold = lab.equal_weight(lab.holdout_blocks)
    champ = load_champion(settings)
    events = []

    # Re-validate the champion (if it is a model) on today's data.
    champ_hold_ir = ew_hold["ir"]
    if champ and champ.get("kind") in ("model", "rule"):
        try:
            c_search, c_hold = evaluate(lab, champ, lab.search_blocks), evaluate(lab, champ, lab.holdout_blocks)
            champ_hold_ir = c_hold["ir"]
            if c_search["ir"] < 0 or c_hold["active_return"] < -rc["demote_holdout_lag"]:
                reason = (f"재검증 실패: 탐색구간 IR {c_search['ir']:.2f}, 보류구간 초과수익 "
                          f"{c_hold['active_return']:+.1%} → 균등보유로 복귀")
                champ = _champion_record("equal_weight", None, equal_weight_portfolio(), ew_search,
                                         ew_hold, reason)
                champ_hold_ir = ew_hold["ir"]
                events.append({"event": "demote", "reason": reason})
            else:
                champ["search"], champ["holdout"] = c_search, c_hold
        except Exception as exc:  # a broken champion spec must never block the loop
            LOG.exception("champion re-validation failed")
            champ = _champion_record("equal_weight", None, equal_weight_portfolio(), ew_search, ew_hold,
                                     f"챔피언 재검증 오류({exc}) → 균등보유")
            events.append({"event": "demote", "reason": str(exc)})
    if champ is None:
        champ = _champion_record("equal_weight", None, equal_weight_portfolio(), ew_search, ew_hold,
                                 "초기값: 검증된 모델이 생길 때까지 균등보유")
        events.append({"event": "init", "reason": champ["reason"]})
    elif champ.get("kind") == "equal_weight":
        champ["search"], champ["holdout"] = ew_search, ew_hold
        champ["portfolio"] = equal_weight_portfolio()
        champ["overrides"]["strategy"] = {**champ["portfolio"], "fractional": True}

    # Candidate queue: seeds not tried yet, then mutations of the leaderboard, then random specs.
    tried = set(state.get("tried_models", []))
    queue = sorted((m for m in seed_models(lab.base) if spec_id(m) not in tried), key=cost_units)
    ports = portfolio_grid(lab.base, lab.n_stocks)
    results: list[dict] = []
    sec_per_unit: list[float] = []
    overhead: list[float] = []
    n_models, skipped, n_screened = 0, 0, 0
    n_rules = 0
    seed_ids = {spec_id(m) for m in seed_models(lab.base)}
    n_screen = int(rc["screen_blocks"])
    screen_scores: list[float] = []
    for rspec in rules.rule_specs():
        key = f"rule:{spec_id(rspec)}"
        if time.time() - t_start > budget * 0.5:
            break
        first = key not in tried
        try:
            rows, ic = evaluate_rule(lab, rspec, rules.rule_portfolios(rspec), lab.search_blocks)
        except Exception:
            LOG.exception("rule %s failed", rspec)
            continue
        tried.add(key)
        n_rules += 1
        for r in rows:
            r["ic"], r["id"] = ic, row_id(r)
            if first:  # the same rule on next week's data is not a new idea: count it once
                sr = r["metrics"]["sr_period"]
                state["n_trials"] += 1
                state["sr_sum"] += sr
                state["sr_sumsq"] += sr * sr
            results.append(r)
        LOG.info("rule %s best IR %.2f", describe(None, rows[0]["portfolio"], rspec),
                 max(r["metrics"]["ir"] for r in rows))
    while True:
        remaining = budget - (time.time() - t_start)
        if remaining <= 0 or (max_models is not None and n_models + n_screened >= max_models):
            break
        if not queue:
            parents = [b["model"] for b in board if b.get("model")][:8] or seed_models(lab.base)
            for _ in range(6):
                cand = mutate(rng.choice(parents), rng) if rng.random() < 0.7 else random_model(rng)
                if cand["features"] not in FEATURE_SETS:
                    continue
                if spec_id(cand) not in tried:
                    queue.append(cand)
            if not queue:
                break
        spec = normalize_model(queue.pop(0))
        sid = spec_id(spec)
        rate = float(np.median(sec_per_unit)) if sec_per_unit else 0.02
        fixed = float(np.median(overhead)) if overhead else 30.0
        if cost_units(spec) * rate + fixed > remaining:
            skipped += 1  # too expensive for what is left of this run; it stays untried for a later run
            if skipped > 30:
                break
            continue
        tried.add(sid)
        t0 = time.time()
        timing: dict = {}
        fit0, blocks0 = lab.fit_seconds, lab.blocks_fitted
        try:
            if 0 < n_screen < len(lab.search_blocks) and sid not in seed_ids:
                # Successive halving: a cheap look at the latest blocks first; the fits are reused if it passes.
                srows, sic = evaluate_model(lab, spec, ports, lab.search_blocks[-n_screen:], timing)
                score = max(r["metrics"]["ir"] for r in srows)
                bar = (float(np.quantile(screen_scores, rc["screen_quantile"])) if len(screen_scores) >= 4
                       else -math.inf)
                screen_scores.append(score)
                passed = (sic or 0) > 0 and score >= bar
            else:
                passed = True
            if passed:
                rows, ic = evaluate_model(lab, spec, ports, lab.search_blocks, timing)
        except Exception:
            LOG.exception("candidate %s failed", sid)
            continue
        finally:
            fitted = lab.blocks_fitted - blocks0
            if fitted:
                sec_per_unit.append((lab.fit_seconds - fit0) / (cost_units(spec) * fitted / len(lab.search_blocks)))
                overhead.append(timing.get("rest", 0.0) + timing.get("frame", 0.0) * 0.3)
        took = time.time() - t0
        if not passed:
            n_screened += 1
            state["n_trials"] += len(srows)  # screened-out variants still count in the multiple-testing correction
            LOG.info("model %s screened out (IC %s, IR %.2f) %.0fs", sid, sic, score, took)
            continue
        n_models += 1
        for r in rows:
            r["ic"], r["id"] = ic, row_id(r)
            sr = r["metrics"]["sr_period"]
            state["n_trials"] += 1
            state["sr_sum"] += sr
            state["sr_sumsq"] += sr * sr
            results.append(r)
        LOG.info("model %s (%s/%s/%.1f) %.0fs best IR %.2f", sid, spec["target"], spec["features"], spec["blend_hgb"], took,
                 max(r["metrics"]["ir"] for r in rows))

    # Multiple-testing correction over every variant ever tried.
    n = max(1, state["n_trials"])
    mean = state["sr_sum"] / n
    sr_var = max(0.0, state["sr_sumsq"] / n - mean * mean)
    for r in results:
        m = r["metrics"]
        r["dsr"] = deflated_sharpe(m["sr_period"], m["days"], m["skew"], m["kurt"], n, sr_var)
        r["evaluated_at"] = datetime.now(UTC).isoformat(timespec="seconds")

    # Leaderboard (search-window evidence only).
    merged = {b["id"]: b for b in board}
    for r in results:
        merged[r["id"]] = {k: r.get(k) for k in ("id", "model", "rule", "portfolio", "metrics", "dsr", "ic",
                                                  "evaluated_at")}
    board = sorted(merged.values(), key=lambda b: -(b["metrics"].get("ir") or -9))[: int(rc["leaderboard_size"])]

    # Single holdout look for the best new challenger.
    decision = {"promoted": False}
    search_keys = ("significant_after_trials", "ranking_skill", "information_ratio", "beats_equal_weight",
                   "drawdown_ok")

    def search_ok(r: dict) -> bool:
        g = gate_rules(r, ew_search, champ_hold_ir, rc)
        return all(g[k] for k in search_keys)

    # The holdout look goes to the best candidate that already passes every search-window rule, if any.
    best = max(results, key=lambda r: (search_ok(r), r["metrics"]["ir"]), default=None)
    if best is not None:
        state["holdout_looks"] += 1
        best["holdout"] = evaluate(lab, best, lab.holdout_blocks)
        gate = gate_rules(best, ew_search, champ_hold_ir, rc)
        decision = {"promoted": all(gate.values()), "candidate": best["id"], "rules": gate,
                    "description": describe(best["model"], best["portfolio"], best.get("rule"))}
        if decision["promoted"]:
            reason = (f"표본 외 검증 통과: 탐색구간 IR {best['metrics']['ir']:.2f}, DSR {best['dsr']:.2f}, "
                      f"보류구간 초과수익 {best['holdout']['active_return']:+.1%}")
            prev = champ.get("id")
            champ = _champion_record("rule" if best.get("rule") else "model", best["model"], best["portfolio"],
                                     best["metrics"], best["holdout"], reason, gate, best["dsr"], best.get("rule"))
            events.append({"event": "promote", "from": prev, "to": champ["id"], "reason": reason})

    state["runs"] += 1
    state["tried_models"] = sorted(tried)[-5000:]
    state["last_run"] = datetime.now(UTC).isoformat(timespec="seconds")
    for e in events:
        _log_event(settings, e)
    _write(out_dir / "champion.json", champ)
    _write(out_dir / "leaderboard.json", board)
    _write(out_dir / "state.json", state)
    summary = {
        "minutes": round((time.time() - t_start) / 60, 1), "models_tried": n_models, "rules_tried": n_rules,
        "models_screened_out": n_screened,
        "variants_tried": len(results),
        "total_trials": state["n_trials"], "holdout_looks": state["holdout_looks"],
        "search_window": [str(d.date()) for d in lab.window(lab.search_blocks)],
        "holdout_window": [str(d.date()) for d in lab.window(lab.holdout_blocks)],
        "equal_weight": {"search": ew_search, "holdout": ew_hold},
        "spy": {"search": lab.buy_and_hold("SPY", lab.search_blocks), "holdout": lab.buy_and_hold("SPY", lab.holdout_blocks)},
        "ew_defended": {"search": lab.equal_weight(lab.search_blocks, defended=True),
                        "holdout": lab.equal_weight(lab.holdout_blocks, defended=True)},
        "champion": {k: champ.get(k) for k in ("id", "kind", "description", "reason", "promoted_at")},
        "decision": decision, "events": events,
        "best": ({"id": best["id"], "description": describe(best["model"], best["portfolio"], best.get("rule")),
                  "ic": best["ic"],
                  "dsr": best["dsr"], "search": best["metrics"], "holdout": best.get("holdout")} if best else None),
    }
    best_rule: dict[tuple, dict] = {}
    for r in results:
        if r.get("rule"):
            k = (r["rule"]["rule"], r["rule"]["universe"], r["rule"].get("blend"))
            if k not in best_rule or r["metrics"]["ir"] > best_rule[k]["metrics"]["ir"]:
                best_rule[k] = r
    summary["rules"] = [{"description": describe(None, r["portfolio"], r["rule"]), "dsr": r["dsr"], "ic": r["ic"],
                         **{k: r["metrics"][k] for k in ("cagr", "sharpe", "max_drawdown", "ir")}}
                        for r in sorted(best_rule.values(), key=lambda r: -r["metrics"]["ir"])]
    _write(out_dir / "last_run.json", summary)
    (out_dir / "report.md").write_text(render_report(summary, board), encoding="utf-8")
    return summary


def _pct(v) -> str:
    return "-" if v is None else f"{v:+.1%}"


def render_report(s: dict, board: list[dict]) -> str:
    ew_s, ew_h = s["equal_weight"]["search"], s["equal_weight"]["holdout"]
    c = s["champion"]
    lines = [
        "# 자동 연구 리포트", "",
        f"- 실행: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} · 소요 {s['minutes']}분 · 이번에 시험한 모델 "
        f"{s['models_tried'] + s.get('models_screened_out', 0)}개 (빠른 선별 탈락 {s.get('models_screened_out', 0)}개) / "
        f"변형 {s['variants_tried']}개 · 누적 시험 {s['total_trials']}개",
        f"- 탐색 구간 {s['search_window'][0]} ~ {s['search_window'][1]} · 보류(잠금) 구간 "
        f"{s['holdout_window'][0]} ~ {s['holdout_window'][1]}", "",
        "## 현재 운용 전략 (챔피언)", "",
        f"**{c['description']}** (`{c['id']}`)", "", f"- 선정 사유: {c['reason']}", f"- 선정 시각: {c['promoted_at']}", "",
        "## 기준선: 균등보유", "",
        "| 구간 | 수익률 | 연환산 | 샤프 | 최대낙폭 |", "|---|---|---|---|---|",
        f"| 탐색 | {_pct(ew_s['total_return'])} | {_pct(ew_s['cagr'])} | {ew_s['sharpe'] or 0:.2f} | "
        f"{_pct(ew_s['max_drawdown'])} |",
        f"| 보류 | {_pct(ew_h['total_return'])} | {_pct(ew_h['cagr'])} | {ew_h['sharpe'] or 0:.2f} | "
        f"{_pct(ew_h['max_drawdown'])} |",
    ]
    rows = [(f"{w} · {name}", (s.get(k) or {}).get(key)) for k, name in (("spy", "SPY만 보유"),
            ("ew_defended", "균등보유 + 하락장 방어")) for w, key in (("탐색", "search"), ("보류", "holdout"))]
    for label, m in rows:
        if m:
            lines.append(f"| {label} | {_pct(m.get('total_return'))} | {_pct(m.get('cagr'))} | {m.get('sharpe') or 0:.2f} | "
                         f"{_pct(m.get('max_drawdown'))} |")
    lines += ["", "> 균등보유 42종목은 현재 대형주 명단이라 생존 편향으로 과거 성과가 부풀려져 있습니다. "
              "현실적인 비교 기준은 SPY(S&P500 전체)입니다.", ""]
    b = s.get("best")
    if b:
        d = s["decision"]
        lines += ["## 이번 주 최고 도전자", "", f"**{b['description']}** (`{b['id']}`)", "",
                  f"- 탐색 구간: 연환산 {_pct(b['search']['cagr'])} (균등보유 {_pct(b['search']['ew_cagr'])}), "
                  f"정보비율 {b['search']['ir']:.2f}, 최대낙폭 {_pct(b['search']['max_drawdown'])}, "
                  f"IC {b['ic'] if b['ic'] is None else round(b['ic'], 4)}",
                  f"- 다중검정 보정 확률(DSR): {b['dsr']:.2f}",
                  f"- 보류 구간: 수익률 {_pct((b['holdout'] or {}).get('total_return'))}, 균등보유 대비 "
                  f"{_pct((b['holdout'] or {}).get('active_return'))}", "",
                  "| 승격 조건 | 결과 |", "|---|---|"]
        names = {"significant_after_trials": "시험 횟수 보정 후에도 유의", "ranking_skill": "종목 순위 예측력(IC) 양수",
                 "information_ratio": "정보비율 기준 이상",
                 "beats_equal_weight": "탐색 구간에서 균등보유보다 높은 수익", "drawdown_ok": "최대낙폭 허용 범위",
                 "holdout_beats_equal_weight": "보류 구간에서 균등보유 초과", "holdout_beats_champion": "보류 구간에서 챔피언 초과"}
        lines += [f"| {names.get(k, k)} | {'통과' if v else '미달'} |" for k, v in d.get("rules", {}).items()]
        lines += ["", f"**결론: {'승격 — 다음 신호부터 이 전략을 사용' if d['promoted'] else '현재 챔피언 유지'}**", ""]
    if s.get("rules"):
        lines += ["## 규칙 전략: ETF·배당·멀티팩터 (탐색 구간, 계열별 최고)", "",
                  f"균등보유: 연환산 {_pct(ew_s['cagr'])}, 샤프 {ew_s['sharpe'] or 0:.2f}, 최대낙폭 {_pct(ew_s['max_drawdown'])}"
                  " · 배당은 원천징수 15% 뒤 금액으로 계산", "",
                  "| 전략 | 연환산 | 샤프 | 최대낙폭 | 정보비율 | DSR |", "|---|---|---|---|---|---|"]
        lines += [f"| {r['description']} | {_pct(r['cagr'])} | {r['sharpe'] or 0:.2f} | {_pct(r['max_drawdown'])} | "
                  f"{r['ir']:.2f} | {(r['dsr'] or 0):.2f} |" for r in s["rules"]]
        lines += [""]
    lines += ["## 순위표 (탐색 구간 정보비율 상위 10)", "", "| # | 전략 | 연환산 | 정보비율 | DSR | 최대낙폭 |",
              "|---|---|---|---|---|---|"]
    for i, e in enumerate(board[:10], 1):
        m = e["metrics"]
        lines.append(f"| {i} | {describe(e.get('model'), e['portfolio'], e.get('rule'))} | {_pct(m['cagr'])} | {m['ir']:.2f} | "
                     f"{(e.get('dsr') or 0):.2f} | {_pct(m['max_drawdown'])} |")
    lines += ["", "> 과거 검증을 통과해도 미래 수익을 보장하지 않습니다. 종목 목록이 현재 대형주라 과거 성과가 "
              "실제보다 좋아 보이는 생존 편향이 있습니다. 실제 주문은 직접 판단해 실행하세요.", ""]
    return "\n".join(lines)


def live_check(settings: Settings) -> dict:
    """Demote a model champion whose live paper trading lags equal weight by more than ``live_max_lag``."""
    rc = research_cfg(settings)
    champ = load_champion(settings)
    if not champ or champ.get("kind") not in ("model", "rule"):
        return {"status": "skip"}
    path = settings.paths.paper / "equity.csv"
    if not path.exists():
        return {"status": "no paper ledger"}
    eq = pd.read_csv(path, parse_dates=["date"])
    eq = eq[(eq["mode"] == "live") & (eq["date"] >= pd.Timestamp(champ["promoted_at"][:10]))].set_index("date")
    if len(eq) < rc["live_min_days"]:
        return {"status": "waiting", "days": len(eq)}
    _, closes = adjusted_prices(Store(settings.paths.db), settings.active_tickers)  # equal weight over members
    member = member_frame(settings, closes.index, closes.columns)
    ew = closes.pct_change(fill_method=None).where(member).mean(axis=1).reindex(eq.index).fillna(0.0).iloc[1:]
    strat = float(eq["equity"].iloc[-1] / eq["equity"].iloc[0] - 1)
    bench = float((1 + ew).prod() - 1)
    if strat - bench >= -rc["live_max_lag"]:
        return {"status": "ok", "days": len(eq), "strategy": strat, "equal_weight": bench}
    reason = f"실전 모의매매 {len(eq)}거래일 동안 균등보유 대비 {strat - bench:+.1%} → 균등보유로 복귀"
    port = equal_weight_portfolio()
    new = _champion_record("equal_weight", None, port, champ.get("search") or {}, None, reason)
    _write(_dir(settings) / "champion.json", new)
    _log_event(settings, {"event": "demote", "from": champ.get("id"), "to": new["id"], "reason": reason})
    return {"status": "demoted", "reason": reason}
