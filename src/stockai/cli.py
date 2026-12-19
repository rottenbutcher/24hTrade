"""Command line entry point: ``python -m stockai.cli <command>`` or ``stockai <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from . import config


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1, default=str))


def cmd_collect(args, s):
    from .collect import collect

    def progress(msg, frac):
        print(f"[{frac * 100:5.1f}%] {msg}", flush=True)

    only = set(args.only.split(",")) if args.only else None
    report = collect(s, only=only, progress=progress)
    print(f"성공 {len(report['ok'])}개, 실패 {len(report['failed'])}개, 건너뜀(ECOS 키 없음) {len(report['skipped'])}개")
    for k, v in report["failed"].items():
        print(f"  실패 {k}: {v}")
    return 0 if report["ok"] else 1


def cmd_coverage(args, s):
    from .store import Store

    cov = Store(s.paths.db).coverage()
    with __import__("pandas").option_context("display.max_rows", 500, "display.width", 200):
        print(cov.to_string(index=False))
    return 0


def cmd_dataset(args, s):
    from .features import build_dataset, save_dataset

    ds = build_dataset(s)
    path = save_dataset(s, ds)
    print(f"데이터셋 저장: {path}  행 {len(ds.frame):,}  피처 {len(ds.feature_cols)}개  "
          f"기간 {ds.frame['date'].min().date()} ~ {ds.frame['date'].max().date()}")
    return 0


def cmd_train(args, s):
    from .model import train

    result = train(s, cv=not args.no_cv, quick=args.quick)
    _print(result["summary"])
    return 0


def cmd_coefficients(args, s):
    from .coefficients import compute_base

    base = compute_base(s)
    print(f"기준 계수 저장: {s.paths.coefficients / 'base.json'}  종목 {len(base['sensitivities'])}개")
    for c in base["composites"].values():
        print(f"  {c['label']}: {c['value']:.1f}")
    return 0


def cmd_news_validate(args, s):
    from .news import load_digest

    bad = 0
    for path in args.files:
        try:
            d = load_digest(path)
            print(f"OK  {path}  ({d['date']} {d['session']}, 팩터 {len(d['factors'])}개)")
        except Exception as exc:
            bad += 1
            print(f"ERR {path}: {exc}")
    return 1 if bad else 0


def cmd_adjust(args, s):
    from .adjust import run_adjust

    result = run_adjust(s, force=args.force, dry_run=args.dry_run)
    _print({k: v for k, v in result.items() if k != "coefficients"})
    return 0


def cmd_predict(args, s):
    from .signals import predict_today

    sig = predict_today(s, decision_date=args.date)
    print(f"신호 저장: {sig['path']}  결정일 {sig['decision_date']}")
    for row in sig["ranking"][:10]:
        print(f"  {row['name']:<12} 점수 {row['score'] * 100:+.2f}%  (모델 {row['ml'] * 100:+.2f}%, "
              f"팩터 {row['overlay'] * 100:+.2f}%)  {row['action']}")
    return 0


def cmd_paper(args, s):
    from .paper import run_paper

    _print(run_paper(s))
    return 0


def cmd_replay(args, s):
    from .paper import replay

    _print(replay(s, days=args.days))
    return 0


def cmd_paper_reset(args, s):
    from .paper import reset_account

    _print(reset_account(s, capital=args.capital, after=args.after))
    return 0


def cmd_daily(args, s):
    """Cloud job, once per weekday after the Asian close and before the US open (18:17 KST, two backup runs):
    settle = fill earlier signals at their actual open/close and retrain weekly;
    signal = news-based coefficient adjustment (every 2 days) and the signal for the coming session.
    Settling here rather than right after the close avoids Yahoo's late final bars."""
    from .collect import collect

    if getattr(args, "if_needed", False):
        from .signals import signal_ready

        ready = signal_ready(s)
        if ready:
            print(f"이미 오늘 작업 완료: {ready} 신호가 있습니다 (예비 실행이라 건너뜀)")
            return 0
    report = collect(s)
    print(f"수집: 성공 {len(report['ok'])} 실패 {len(report['failed'])}")
    if args.phase in ("all", "settle"):
        from .coefficients import compute_base
        from .model import ensure_model
        from .paper import run_paper
        from .research import live_check

        _print(run_paper(s))
        live = live_check(s)
        if live["status"] == "demoted":
            print(f"챔피언 강등: {live['reason']}")
            s = config.load(s.paths.home)
        if ensure_model(s):
            compute_base(s)
            print("모델 재학습 · 계수 재계산")
        else:
            from .coefficients import refresh_styles

            if refresh_styles(s):
                print("문헌 팩터 백분위 갱신")
    if args.phase in ("all", "signal"):
        from .adjust import run_adjust
        from .model import ensure_model
        from .signals import predict_today

        ensure_model(s)
        adj = run_adjust(s)
        print(f"계수 조정: {adj['status']}")
        sig = predict_today(s)
        print(f"신호: {sig['path']}")
    return 0


def cmd_research(args, s):
    from .research import run

    out = run(s, minutes=args.minutes, max_models=args.max_models, seed=args.seed)
    _print({k: out[k] for k in ("minutes", "models_tried", "variants_tried", "total_trials", "champion", "decision")})
    return 0


def cmd_defense_study(args, s):
    import json

    from .defense import render_study, study

    res = study(s, start=args.start)
    out = s.paths.outputs / "research"
    out.mkdir(parents=True, exist_ok=True)
    (out / "defense_study.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "defense_study.md").write_text(render_study(res), encoding="utf-8")
    _print({name: {b: {k: round(r[b][k], 4) for k in ("cagr", "max_drawdown", "calmar")} for b in ("ew", "spy")}
            for name, r in res["variants"].items()})
    return 0


def cmd_factor_study(args, s):
    import json

    from .factors import render_study, study

    res = study(s, start=args.start)
    out = s.paths.outputs / "research"
    out.mkdir(parents=True, exist_ok=True)
    (out / "factor_study.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "factor_study.md").write_text(render_study(res), encoding="utf-8")
    _print({b["name"]: {k: round(b["plain"][k], 4) for k in ("cagr", "max_drawdown", "sharpe")}
            for b in res["books"] if b["kind"] != "single"})
    return 0


def cmd_broker(args, s):
    from .broker import KisError, broker_cfg, broker_status, client_from_env, run_broker

    try:
        if args.action == "daily":  # one process, one access token (KIS issues at most one token per minute)
            client = client_from_env(broker_cfg(s))
            if client is not None:
                try:
                    _print({"fills": broker_status(s, args.date, client=client)})
                except KisError as e:  # a failed fill check must not block today's orders
                    _print({"fills": {"status": "error", "error": str(e)}})
            out = run_broker(s, dry_run=args.dry_run, force=args.force, client=client)
        elif args.action == "status":
            out = broker_status(s, args.date)
        else:
            out = run_broker(s, dry_run=args.dry_run, force=args.force)
    except KisError as e:
        _print({"status": "error", "error": str(e)})
        return 1
    _print(out)
    return 0 if out.get("status") not in ("aborted", "error") else 1


def cmd_universe_update(args, s):
    from .universe import fetch_sp500, refresh

    f = s.universe.get("stocks_file")
    if not f:
        _print({"status": "skip", "reason": "[universe].stocks_file 이 설정되지 않음"})
        return 0
    try:
        out = refresh(s.paths.home / f, fetch_sp500())
    except Exception as exc:  # a failed refresh keeps the previous file; the weekly job carries on
        _print({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        return 0
    _print({"status": "ok", **out})
    return 0


def market_today(s) -> str:
    """Today's date where the market trades (the universe timezone), as YYYY-MM-DD."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo(s.universe.get("timezone", "America/New_York"))).date().isoformat()


def cmd_universe_add(args, s):
    from .universe import add_extra

    f = s.universe.get("extra_file")
    if not f:
        _print({"status": "skip", "reason": "[universe].extra_file 이 설정되지 않음"})
        return 1
    index_rows = [r for r in s.universe_rows if not r.get("extra")]
    out = add_extra(s.paths.home / f, index_rows, args.tickers, market_today(s))
    _print({"status": "ok" if out["added"] else "unchanged", **out,
            "note": "추가한 날부터 신호·매매 대상입니다. 클라우드에 쓰려면 이 파일을 커밋·푸시하세요." if out["added"] else ""})
    return 0 if out["added"] or not out["skipped"] else 1


def cmd_universe_remove(args, s):
    from .universe import remove_extra

    f = s.universe.get("extra_file")
    out = remove_extra(s.paths.home / f, args.tickers, market_today(s)) if f else {"removed": [], "not_found": args.tickers}
    _print({"status": "ok" if out["removed"] else "unchanged", **out})
    return 0


def cmd_champion(args, s):
    from .research import load_champion

    c = load_champion(s)
    _print({k: c.get(k) for k in ("id", "kind", "description", "reason", "promoted_at", "summary")} if c else
           {"status": "챔피언 없음 (stockai research 실행 전) — config.toml 설정으로 운용"})
    return 0


def cmd_app(args, s):
    from .app.main import main as app_main

    return app_main(["--browser"] if args.browser else [])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stockai", description="StockAI 주식 예측·모의매매 도구")
    parser.add_argument("--home", help="프로젝트 폴더 (기본: config.toml이 있는 폴더)")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("collect", help="모든 시장·거시 데이터 증분 수집")
    p.add_argument("--only", help="쉼표로 구분한 시리즈 id만 수집")
    p.set_defaults(fn=cmd_collect)
    sub.add_parser("coverage", help="저장된 데이터 범위 확인").set_defaults(fn=cmd_coverage)
    sub.add_parser("dataset", help="학습용 피처·목표 데이터셋 생성").set_defaults(fn=cmd_dataset)
    p = sub.add_parser("train", help="워크포워드 검증 + 최종 모델 학습")
    p.add_argument("--no-cv", action="store_true", help="검증 없이 최종 모델만 학습")
    p.add_argument("--quick", action="store_true", help="빠른 점검용 축소 설정")
    p.set_defaults(fn=cmd_train)
    sub.add_parser("coefficients", help="종목별 팩터 민감도·복합 지표 계산").set_defaults(fn=cmd_coefficients)
    p = sub.add_parser("news-validate", help="뉴스 요약 JSON 검증")
    p.add_argument("files", nargs="+")
    p.set_defaults(fn=cmd_news_validate)
    p = sub.add_parser("adjust", help="뉴스 요약으로 계수 조정 (2일 간격 보장)")
    p.add_argument("--force", action="store_true", help="간격 조건 무시")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_adjust)
    p = sub.add_parser("predict", help="다음 거래일 매매 신호 생성")
    p.add_argument("--date", help="결정일 YYYY-MM-DD (기본: 다음 거래일)")
    p.set_defaults(fn=cmd_predict)
    sub.add_parser("paper", help="대기 신호를 실제 시가로 모의 체결하고 평가").set_defaults(fn=cmd_paper)
    p = sub.add_parser("replay", help="최근 N거래일을 같은 알고리즘으로 재현 (outputs/paper/preview, 실계좌 장부는 그대로)")
    p.add_argument("--days", type=int, default=63)
    p.set_defaults(fn=cmd_replay)
    p = sub.add_parser("paper-reset", help="모의 계좌 장부를 보관하고 새 계좌로 시작 (다음 신호부터 체결)")
    p.add_argument("--capital", type=float, help="시작 금액 달러 (기본: config [strategy].capital)")
    p.add_argument("--after", help="이 날짜(YYYY-MM-DD) 다음 거래일 신호부터 체결 (기본: DB의 마지막 거래일)")
    p.set_defaults(fn=cmd_paper_reset)
    p = sub.add_parser("daily", help="클라우드 일일 작업 (미국장 개장 전): 수집 → 정산 → 계수 조정 → 신호")
    p.add_argument("phase", nargs="?", default="all", choices=["all", "settle", "signal"],
                   help="all(기본) · settle(모의 체결 정산·주간 재학습만) · signal(계수 조정·신호만)")
    p.add_argument("--if-needed", action="store_true",
                   help="다음 미국장 신호가 이미 있으면 건너뜀 (GitHub 예약 실행이 늦을 때를 대비한 예비 실행용)")
    p.set_defaults(fn=cmd_daily)
    p = sub.add_parser("research", help="자동 연구: 새 전략 탐색 → 다중검정 보정 → 보류구간 검증 → 챔피언 교체")
    p.add_argument("--minutes", type=float, help="새 후보 탐색 시간 (기본: config [research].minutes)")
    p.add_argument("--max-models", type=int, help="시험할 모델 수 상한")
    p.add_argument("--seed", type=int)
    p.set_defaults(fn=cmd_research)
    sub.add_parser("champion", help="현재 운용 전략(챔피언) 보기").set_defaults(fn=cmd_champion)
    sub.add_parser("universe-update", help="S&P 500 구성종목 갱신 (위키백과 표 → universe/sp500.csv 편입·제외일 기록)"
                   ).set_defaults(fn=cmd_universe_update)
    p = sub.add_parser("universe-add", help="S&P 500 밖의 미국 종목·ETF를 매매 대상에 추가 (universe/extra.csv)")
    p.add_argument("tickers", nargs="+", help="Yahoo 티커 (예: PLTR IONQ BRK.B)")
    p.set_defaults(fn=cmd_universe_add)
    p = sub.add_parser("universe-remove", help="추가했던 종목을 매매 대상에서 제외 (보유 중이면 다음 실행에서 매도)")
    p.add_argument("tickers", nargs="+")
    p.set_defaults(fn=cmd_universe_remove)
    p = sub.add_parser("broker", help="한국투자증권 주문 연동: run(신호대로 지정가 주문, 기본 모의투자) · status(체결 기록)")
    p.add_argument("action", choices=["daily", "run", "status"], help="daily = status 후 run (토큰 1개로)")
    p.add_argument("--dry-run", action="store_true", help="주문을 보내지 않고 계획만 저장")
    p.add_argument("--force", action="store_true", help="이미 보낸 날이어도 다시 계획·주문")
    p.add_argument("--date", help="status: 확인할 미국 날짜 YYYY-MM-DD (기본: 마지막 주문일)")
    p.set_defaults(fn=cmd_broker)
    p = sub.add_parser("defense-study", help="하락장 방어 방식 비교 (2008·2020·2022 등 포함, outputs/research/defense_study.md)")
    p.add_argument("--start", default="2007-01-03")
    p.set_defaults(fn=cmd_defense_study)
    p = sub.add_parser("factor-study", help="문헌 팩터·멀티팩터 백테스트 (2006~, 2008·2020·2022 포함, outputs/research/factor_study.md)")
    p.add_argument("--start", default="2006-01-03")
    p.set_defaults(fn=cmd_factor_study)
    p = sub.add_parser("app", help="데스크톱 차트 앱 실행")
    p.add_argument("--browser", action="store_true", help="창 대신 기본 브라우저로 열기")
    p.set_defaults(fn=cmd_app)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = config.load(args.home)
    return int(args.fn(args, settings) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
