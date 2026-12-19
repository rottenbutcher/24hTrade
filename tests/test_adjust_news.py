import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from stockai.adjust import adjust_cfg, aggregate, apply_views, overlay, run_adjust
from stockai.coefficients import compute_base
from stockai.news import DigestError, validate

EXAMPLE = Path(__file__).resolve().parents[1] / "routines" / "example_digest.json"


def write_digest(settings, when: datetime, session: str, factors: dict, risk=0.5, conf=0.8):
    d = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    kst = when.astimezone(__import__("datetime").timezone(timedelta(hours=9)))
    d.update(date=kst.date().isoformat(), session=session, generated_at=kst.isoformat(timespec="seconds"),
             factors=factors, risk_off_prob=risk, confidence=conf, tickers={})
    folder = settings.paths.news / kst.strftime("%Y/%m")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{kst.date()}-{session}.json"
    path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return path


def test_example_digest_is_valid():
    validate(json.loads(EXAMPLE.read_text(encoding="utf-8")))


@pytest.mark.parametrize("patch", [
    {"session": "noon"},
    {"risk_off_prob": 1.5},
    {"generated_at": "2026-01-05T07:05:00"},
    {"sources": []},
    {"factors": {"semis": {"outlook": 2, "confidence": 0.5, "sensitivity": 0}}},
])
def test_invalid_digests_are_rejected(patch):
    d = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    d.update(patch)
    with pytest.raises(DigestError):
        validate(d)


def test_unknown_factor_rejected():
    d = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    with pytest.raises(DigestError):
        validate(d, factor_ids={"semis"})


def test_views_are_step_limited_and_bounded(settings):
    cfg = adjust_cfg(settings)
    state = {"factors": {"semis": {"outlook": 0.0, "multiplier": 1.0, "rationale": ""}}, "risk_off": 0.0,
             "ticker_tilts": {}}
    views = {"factors": {"semis": {"outlook": 1.0, "sensitivity": 1.0, "confidence": 1.0, "why": ["x"]}},
             "tickers": {}, "risk_off": 1.0}
    new, changes = apply_views(state, views, cfg, ["semis"])
    assert new["factors"]["semis"]["outlook"] == pytest.approx(cfg["outlook_max_step"])
    assert new["factors"]["semis"]["multiplier"] == pytest.approx(1.0 + cfg["multiplier_max_step"])
    assert new["risk_off"] == pytest.approx(cfg["risk_off_max_step"])
    for _ in range(20):
        new, _ = apply_views(new, views, cfg, ["semis"])
    assert new["factors"]["semis"]["outlook"] <= cfg["outlook_bounds"][1]
    assert new["factors"]["semis"]["multiplier"] <= cfg["multiplier_bounds"][1]
    # without evidence values decay back toward neutral
    empty = {"factors": {}, "tickers": {}, "risk_off": None}
    later, _ = apply_views(new, empty, cfg, ["semis"])
    assert abs(later["factors"]["semis"]["outlook"]) < abs(new["factors"]["semis"]["outlook"])
    assert later["risk_off"] < new["risk_off"]


def test_low_confidence_views_ignored(settings):
    cfg = adjust_cfg(settings)
    digests = [{"date": "d", "session": "am", "_age_hours": 1, "confidence": 0.1, "risk_off_prob": 0.9,
                "factors": {"oil": {"outlook": 1.0, "confidence": 0.1, "sensitivity": 0}}}]
    views = aggregate(digests, cfg)
    assert views["factors"] == {} and views["risk_off"] is None


def test_run_adjust_enforces_two_day_interval(settings):
    compute_base(settings)
    now = datetime(2025, 1, 10, 0, 0, tzinfo=UTC)
    write_digest(settings, now - timedelta(hours=6), "am", {"semis": {"outlook": 0.8, "confidence": 0.9,
                                                                       "sensitivity": 0.0, "rationale": "r"}})
    first = run_adjust(settings, now=now)
    assert first["status"].startswith("adjusted")
    semis = first["coefficients"]["state"]["factors"]["semis"]["outlook"]
    assert 0 < semis <= 0.25
    second = run_adjust(settings, now=now + timedelta(days=1))
    assert second["status"].startswith("skipped")
    assert second["coefficients"]["state"]["factors"]["semis"]["outlook"] == semis
    third = run_adjust(settings, now=now + timedelta(days=2))
    assert third["status"].startswith("adjusted")
    assert (settings.paths.coefficients / "CHANGELOG.md").exists()
    # overlay contribution follows beta sign
    cur = third["coefficients"]
    total, contrib = overlay(cur, "AAA")
    beta = cur["sensitivities"]["AAA"]["betas"]["semis"]
    if abs(beta) > 0:
        assert (contrib["semis"] > 0) == (beta > 0)
    assert abs(total) < 0.05
