"""News-driven, bounded coefficient adjustment (at most once every ``min_interval_days``).

Inputs: base coefficients (learned from data) + the news digests of the last ``lookback_days``.
Adjustable state, all bounded and step-limited by code (the LLM only supplies views):
- factor outlook  o_f ∈ [-1, 1]: expected direction/size of the factor over the forecast horizon (σ units)
- factor multiplier m_f ∈ [0.7, 1.3]: temporary scaling of every stock's β to that factor
- risk_off ∈ [0, 1]: cuts portfolio exposure by up to ``exposure_cut_at_full_risk_off``
- ticker tilt ∈ [-1, 1]: small stock-specific adjustment from company news
Without fresh evidence every value decays back toward its neutral value.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .coefficients import load_base
from .config import Settings
from .news import recent_digests

DEFAULTS = {
    "min_interval_days": 2, "lookback_days": 3, "half_life_hours": 24, "min_confidence": 0.3,
    "outlook_bounds": [-1.0, 1.0], "outlook_max_step": 0.25, "outlook_decay": 0.5,
    "multiplier_bounds": [0.7, 1.3], "multiplier_max_step": 0.1,
    "risk_off_bounds": [0.0, 1.0], "risk_off_max_step": 0.2,
    "exposure_cut_at_full_risk_off": 0.5, "ticker_tilt_max_return": 0.005, "ticker_max_step": 0.34,
}


def adjust_cfg(settings: Settings) -> dict:
    cfg = dict(DEFAULTS)
    cfg.update(settings.cfg.get("adjust", {}))
    return cfg


def clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def step_toward(current: float, target: float, max_step: float, bounds) -> float:
    return round(clip(current + clip(target - current, -max_step, max_step), *bounds), 4)


def neutral_state(base: dict) -> dict:
    return {
        "factors": {fid: {"outlook": 0.0, "multiplier": 1.0, "rationale": ""} for fid in base["factors"]},
        "risk_off": 0.0,
        "ticker_tilts": {},
    }


def aggregate(digests: list[dict], cfg: dict) -> dict:
    """Confidence- and recency-weighted views per factor, ticker and for risk-off."""
    hl = float(cfg["half_life_hours"])
    min_conf = float(cfg["min_confidence"])
    acc: dict = {"factors": {}, "tickers": {}, "risk": [0.0, 0.0]}
    for d in digests:
        decay = 0.5 ** (d.get("_age_hours", 0.0) / hl)
        dconf = float(d["confidence"])
        if dconf >= min_conf:
            acc["risk"][0] += decay * dconf * float(d["risk_off_prob"])
            acc["risk"][1] += decay * dconf
        for fid, f in d["factors"].items():
            conf = float(f["confidence"])
            if conf < min_conf:
                continue
            a = acc["factors"].setdefault(fid, {"w": 0.0, "o": 0.0, "s": 0.0, "dec": 0.0, "conf": 0.0, "why": []})
            w = decay * conf
            a["w"] += w
            a["o"] += w * float(f["outlook"])
            a["s"] += w * float(f["sensitivity"])
            a["dec"] += decay
            a["conf"] += decay * conf
            if f.get("rationale"):
                a["why"].append(f"[{d['date']} {d['session']}] {f['rationale'][:200]}")
        for t, v in (d.get("tickers") or {}).items():
            conf = float(v["confidence"])
            if conf < min_conf:
                continue
            a = acc["tickers"].setdefault(t, {"w": 0.0, "x": 0.0, "dec": 0.0, "conf": 0.0, "why": []})
            w = decay * conf
            a["w"] += w
            a["x"] += w * float(v["sentiment"])
            a["dec"] += decay
            a["conf"] += decay * conf
            if v.get("note"):
                a["why"].append(f"[{d['date']} {d['session']}] {v['note'][:160]}")
    views = {"factors": {}, "tickers": {}, "risk_off": None}
    for fid, a in acc["factors"].items():
        mean_conf = a["conf"] / a["dec"]
        views["factors"][fid] = {
            "outlook": a["o"] / a["w"] * mean_conf,
            "sensitivity": a["s"] / a["w"] * mean_conf,
            "confidence": mean_conf, "why": a["why"][-3:],
        }
    for t, a in acc["tickers"].items():
        mean_conf = a["conf"] / a["dec"]
        views["tickers"][t] = {"tilt": a["x"] / a["w"] * mean_conf, "confidence": mean_conf, "why": a["why"][-2:]}
    if acc["risk"][1] > 0:
        views["risk_off"] = acc["risk"][0] / acc["risk"][1]
    return views


def apply_views(state: dict, views: dict, cfg: dict, factor_ids) -> tuple[dict, list[dict]]:
    new = json.loads(json.dumps(state))
    changes = []
    ob, ms, mb = cfg["outlook_bounds"], cfg["multiplier_max_step"], cfg["multiplier_bounds"]
    for fid in factor_ids:
        cur = new["factors"].setdefault(fid, {"outlook": 0.0, "multiplier": 1.0, "rationale": ""})
        v = views["factors"].get(fid)
        if v is None:
            t_out = cur["outlook"] * float(cfg["outlook_decay"])
            t_mul = 1.0 + (cur["multiplier"] - 1.0) * 0.5
            why = "새 근거 없음 → 기준값 방향으로 감쇠"
        else:
            t_out = v["outlook"]
            t_mul = 1.0 + 0.3 * v["sensitivity"]
            why = " / ".join(v["why"]) or "뉴스 요약 반영"
        o2 = step_toward(cur["outlook"], t_out, float(cfg["outlook_max_step"]), ob)
        m2 = step_toward(cur["multiplier"], t_mul, ms, mb)
        if abs(o2 - cur["outlook"]) > 1e-9 or abs(m2 - cur["multiplier"]) > 1e-9:
            changes.append({"factor": fid, "outlook": [cur["outlook"], o2], "multiplier": [cur["multiplier"], m2],
                            "why": why})
        cur.update({"outlook": o2, "multiplier": m2, "rationale": why})
    r_target = views["risk_off"] if views["risk_off"] is not None else new["risk_off"] * 0.5
    r2 = step_toward(new["risk_off"], r_target, float(cfg["risk_off_max_step"]), cfg["risk_off_bounds"])
    if abs(r2 - new["risk_off"]) > 1e-9:
        changes.append({"factor": "risk_off", "value": [new["risk_off"], r2]})
    new["risk_off"] = r2
    tilts = new.setdefault("ticker_tilts", {})
    for t in set(tilts) | set(views["tickers"]):
        cur = tilts.get(t, {"tilt": 0.0, "why": ""})
        v = views["tickers"].get(t)
        target = v["tilt"] if v else cur["tilt"] * 0.5
        t2 = step_toward(cur["tilt"], target, float(cfg["ticker_max_step"]), (-1.0, 1.0))
        if abs(t2) < 0.01 and not v:
            tilts.pop(t, None)
            continue
        tilts[t] = {"tilt": t2, "why": " / ".join(v["why"]) if v else "감쇠"}
    return new, changes


def build_current(base: dict, state: dict, cfg: dict, meta: dict) -> dict:
    return {
        "as_of": base["as_of"], "base_created_at": base["created_at"], **meta,
        "horizon_days": base["horizon_days"], "overlay_lambda": base["overlay_lambda"],
        "exposure": round(1.0 - float(cfg["exposure_cut_at_full_risk_off"]) * state["risk_off"], 4),
        "ticker_tilt_max_return": float(cfg["ticker_tilt_max_return"]),
        "state": state,
        "factors": base["factors"], "sensitivities": base["sensitivities"], "composites": base["composites"],
        "styles": base.get("styles"), "model": base.get("model", {}),
    }


def load_current(settings: Settings) -> dict | None:
    path = settings.paths.coefficients / "current.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def run_adjust(settings: Settings, force: bool = False, dry_run: bool = False, now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    cfg = adjust_cfg(settings)
    base = load_base(settings)
    previous = load_current(settings) or {}
    state = previous.get("state") or neutral_state(base)
    last = previous.get("last_adjusted_at")
    due = force or not last or (now - datetime.fromisoformat(last)) >= timedelta(days=float(cfg["min_interval_days"]),
                                                                               hours=-3)
    digests, errors = recent_digests(settings.paths.news, now, float(cfg["lookback_days"]), settings.paths.home)
    result = {"status": "skipped (2일 간격 미도래)", "digests": [_rel(d["_path"], settings.paths.home) for d in digests], "errors": errors,
              "changes": []}
    meta = {"last_adjusted_at": last, "updated_at": now.isoformat(timespec="seconds"),
            "digests_used": previous.get("digests_used", [])}
    if due and not digests and not previous:
        due = False  # bootstrap: write a neutral state without consuming the 2-day slot
        result["status"] = "initialized (뉴스 요약 없음, 중립 상태)"
    if due:
        views = aggregate(digests, cfg)
        state, changes = apply_views(state, views, cfg, list(base["factors"]))
        meta.update({"last_adjusted_at": now.isoformat(timespec="seconds"),
                     "digests_used": [_rel(d["_path"], settings.paths.home) for d in digests]})
        result.update({"status": f"adjusted (요약 {len(digests)}개)", "changes": changes})
    current = build_current(base, state, cfg, meta)
    result["coefficients"] = current
    if dry_run:
        return result
    out = settings.paths.coefficients
    (out / "current.json").write_text(json.dumps(current, ensure_ascii=False, indent=1), encoding="utf-8")
    if due:
        hist = out / "history"
        hist.mkdir(exist_ok=True)
        snap = {"adjusted_at": meta["last_adjusted_at"], "state": state, "exposure": current["exposure"],
                "digests_used": meta["digests_used"], "changes": result["changes"]}
        (hist / f"{now.strftime('%Y-%m-%d')}.json").write_text(json.dumps(snap, ensure_ascii=False, indent=1),
                                                                encoding="utf-8")
        _append_changelog(out / "CHANGELOG.md", now, result["changes"], len(digests), base)
    return result


def _rel(path: str | Path, home: Path) -> str:
    """Digest path relative to the project (portable between this PC and GitHub Actions)."""
    try:
        return Path(path).resolve().relative_to(Path(home).resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _append_changelog(path, now, changes, n_digests, base) -> None:
    lines = [f"\n## {now.strftime('%Y-%m-%d %H:%M UTC')} — 뉴스 요약 {n_digests}개 반영\n"]
    if not changes:
        lines.append("- 변경 없음\n")
    for c in changes:
        if c["factor"] == "risk_off":
            lines.append(f"- **위험회피 수준**: {c['value'][0]:.2f} → {c['value'][1]:.2f}\n")
            continue
        label = base["factors"].get(c["factor"], {}).get("label", c["factor"])
        lines.append(f"- **{label}** 전망 {c['outlook'][0]:+.2f} → {c['outlook'][1]:+.2f}, "
                     f"민감도 배수 {c['multiplier'][0]:.2f} → {c['multiplier'][1]:.2f}  \n  근거: {c['why'][:400]}\n")
    if not path.exists():
        path.write_text("# 계수 조정 이력\n\n뉴스 요약 기반 자동 조정 기록입니다. 범위·변경폭은 코드가 제한합니다.\n",
                        encoding="utf-8")
    with path.open("a", encoding="utf-8") as fh:
        fh.writelines(lines)


def overlay(current: dict, ticker: str) -> tuple[float, dict]:
    """Expected h-day log return implied by factor outlook × adjusted sensitivities (+ ticker tilt)."""
    sens = current["sensitivities"].get(ticker)
    if not sens:
        return 0.0, {}
    h = float(current["horizon_days"])
    lam = float(current["overlay_lambda"])
    contrib = {}
    for fid, beta_pct in sens["betas"].items():
        st = current["state"]["factors"].get(fid)
        if not st:
            continue
        contrib[fid] = lam * (beta_pct / 100.0) * st["multiplier"] * st["outlook"] * math.sqrt(h)
    tilt = current["state"].get("ticker_tilts", {}).get(ticker, {}).get("tilt", 0.0)
    if tilt:
        contrib["ticker_news"] = tilt * float(current["ticker_tilt_max_return"])
    return float(sum(contrib.values())), contrib
