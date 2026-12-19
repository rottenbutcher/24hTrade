"""Generate the three notebooks in notebooks/ (run: python scripts/build_notebooks.py).

Notebooks work locally (VS Code / Jupyter, inside this project) and on Google Colab (they clone the
cloud repository first). Charts use plotly with the project palette; one y-axis per chart.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

SETUP = r'''# ── 설정: 로컬(이 프로젝트 폴더)과 Google Colab 모두 지원 ─────────────────────
import os, sys, json, subprocess, pathlib
IN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/<YOUR_GITHUB_ID>/stock-ai.git"   # ← 클라우드 저장소 주소로 바꾸세요

if IN_COLAB:
    token = None
    try:
        from google.colab import userdata
        token = userdata.get("GITHUB_TOKEN")        # 비공개 저장소: 왼쪽 🔑(Secrets)에 GITHUB_TOKEN 등록
    except Exception:
        pass
    url = REPO_URL.replace("https://", f"https://{token}@") if token else REPO_URL
    if not pathlib.Path("stock-ai").exists():
        subprocess.run(["git", "clone", "--depth", "1", url, "stock-ai"], check=True)
    else:
        subprocess.run(["git", "-C", "stock-ai", "pull", "--ff-only"], check=True)
    HOME = pathlib.Path("stock-ai").resolve()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(HOME)], check=True)
else:
    HOME = pathlib.Path.cwd().resolve()
    while not (HOME / "config.toml").exists() and HOME != HOME.parent:
        HOME = HOME.parent
    sys.path.insert(0, str(HOME / "src"))
os.environ["STOCKAI_HOME"] = str(HOME)
OUT = HOME / "outputs"
print("프로젝트 폴더:", HOME)
'''

STYLE = r'''import pandas as pd, numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from IPython.display import display, Markdown

# 팔레트(라이트): 범주형 고정 순서 · 상승 빨강/하락 파랑(한국 관례) · 차트당 y축 하나
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
UP, DOWN, MUTED = "#ec4647", "#257de0", "#666666"
pio.templates["stockai"] = go.layout.Template(layout=dict(
    colorway=PALETTE, font=dict(family="system-ui, Segoe UI, Malgun Gothic, sans-serif", size=12, color="#191919"),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", hovermode="x unified",
    xaxis=dict(gridcolor="#e7e7e7", linecolor="#c2c2c2", zeroline=False),
    yaxis=dict(gridcolor="#e7e7e7", linecolor="#c2c2c2", zeroline=False),
    legend=dict(orientation="h", y=1.08, x=0), margin=dict(l=50, r=20, t=60, b=40)))
pio.templates.default = "stockai"
pio.renderers.default = "colab" if IN_COLAB else "notebook_connected"
pd.set_option("display.max_columns", 50, "display.width", 200)

def read_json(p):
    p = pathlib.Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

# 시장 설정 (미국 주식, 달러): 기준 지수와 모의 계좌 시작 금액
import tomllib
CFG = tomllib.loads((HOME / "config.toml").read_text(encoding="utf-8"))
BENCH = CFG.get("universe", {}).get("benchmark", "SPX")
_bench = next((m for m in CFG.get("market", []) if m["id"] == BENCH), {})
BENCH_LABEL, BENCH_SYMBOL = _bench.get("label", BENCH), _bench.get("symbol", "^GSPC")
CAPITAL = CFG.get("strategy", {}).get("capital", CFG.get("strategy", {}).get("capital_krw", 10_000))

def usd(v):
    """Markdown용 달러 표기 ($는 수식 기호라 이스케이프)."""
    return f"\\${v:,.2f}"
'''


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


def notebook(cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                      "language_info": {"name": "python"}}
    return nb


MONITOR = [
    md("# 📊 StockAI 모의매매 모니터\n\n클라우드(GitHub Actions)가 매일 만든 **신호 · 모의 체결 · 계좌 평가 · 계수 조정 · 뉴스 요약**을 "
       "한 번에 확인합니다. 위에서부터 차례로 실행하세요.\n\n"
       "- 로컬: 이 프로젝트 폴더에서 실행 (먼저 `git pull`로 최신 결과를 받으세요)\n"
       "- Colab: 첫 셀의 `REPO_URL`을 바꾸고, 비공개 저장소면 Secrets에 `GITHUB_TOKEN`을 등록\n\n"
       "> 모든 매매는 **모의매매**입니다. 실제 주문은 직접 판단해 증권사 앱에서 하세요."),
    code(SETUP),
    code(STYLE),
    md("## 1. 모델 검증 상태\n표본 외(워크포워드) 검증 기준을 통과하지 못한 모델의 신호는 **실험용**입니다."),
    code(r'''rep = read_json(OUT / "reports" / "train_report.json") or {}
gate = rep.get("gate", {})
v = gate.get("values", {})
status = "✅ 통과" if gate.get("passed") else "⚠️ 미통과 (실험용 신호)"
display(Markdown(f"""**검증 결과: {status}** · 검증 시각 {rep.get('validated_at', '—')}

| 항목 | 값 | 기준 |
|---|---|---|
| 표본 외 IC 평균 | {v.get('ic_mean', float('nan')):.4f} | ≥ 0.02 |
| IC t-통계량 | {v.get('ic_tstat', float('nan')):.2f} | ≥ 2.0 |
| 전략 샤프 | {v.get('sharpe', float('nan')):.2f} | ≥ 0.5 |
| 균등보유 샤프 | {v.get('equal_weight_sharpe', float('nan')):.2f} | 전략이 이 이상 |
"""))'''),
    md("## 2. 계좌 요약"),
    code(r'''book = read_json(OUT / "paper" / "book.json")
if book:
    ret = book["equity"] / CAPITAL - 1
    display(Markdown(f"**평가금액 {usd(book['equity'])}** (시작 {usd(CAPITAL)}) · 누적 {ret:+.2%} · 현금 {usd(book['cash'])} · "
                     f"보유 {len(book['positions'])}종목 · 마지막 처리일 {book['last_processed_date']}"))
    pos = pd.DataFrame(book["positions"])
    if not pos.empty:
        pos["수익률"] = pos["last_price"] / pos["entry_price"] - 1
        pos["평가금액"] = pos["shares"] * pos["last_price"]
        display(pos[["name", "ticker", "shares", "entry_price", "last_price", "수익률", "평가금액", "held_days", "entry_date"]]
                .rename(columns={"name": "종목", "shares": "수량", "entry_price": "평균단가(달러)", "last_price": "현재가(달러)",
                                 "평가금액": "평가금액(달러)", "held_days": "보유일", "entry_date": "매수일"})
                .style.format({"평균단가(달러)": "{:,.2f}", "현재가(달러)": "{:,.2f}", "수익률": "{:+.2%}", "평가금액(달러)": "{:,.2f}"}))
else:
    print("모의매매 장부가 없습니다. `stockai replay` 또는 클라우드 일일 작업이 만듭니다.")'''),
    md("## 3. 평가금액 vs 기준 지수(S&P 500) (시작일 = 100)\n두 선을 같은 기준(100)으로 맞춰 한 축에 그립니다. 아래는 고점 대비 낙폭입니다."),
    code(r'''eq = pd.read_csv(OUT / "paper" / "equity.csv", parse_dates=["date"]) if (OUT / "paper" / "equity.csv").exists() else pd.DataFrame()

def bench_close(start):
    db = HOME / "data" / "market.sqlite"
    if db.exists():
        import sqlite3
        with sqlite3.connect(db) as con:
            k = pd.read_sql_query("SELECT date, close FROM ohlcv WHERE ticker=? AND date>=? ORDER BY date", con, params=[BENCH, str(start.date())])
        if len(k):
            return k.assign(date=pd.to_datetime(k["date"])).set_index("date")["close"]
    import yfinance as yf  # Colab: 시세 DB가 없으면 바로 받기
    k = yf.download(BENCH_SYMBOL, start=str(start.date()), progress=False, auto_adjust=False)
    return k["Close"].squeeze()

if len(eq):
    k = bench_close(eq["date"].min()).reindex(eq["date"]).ffill()
    fig = go.Figure()
    fig.add_scatter(x=eq["date"], y=100 * eq["equity"] / eq["equity"].iloc[0], name="모의계좌", line=dict(width=2, color=PALETTE[0]))
    fig.add_scatter(x=eq["date"], y=100 * k.values / k.values[0], name=BENCH_LABEL, line=dict(width=2, color=MUTED))
    if (eq["mode"] == "live").any():
        first_live = eq.loc[eq["mode"] == "live", "date"].min()
        fig.add_vline(x=first_live, line=dict(width=1.5, dash="dash", color=MUTED))
        fig.add_annotation(x=first_live, y=1, yref="paper", text="실시간 모의매매 시작", showarrow=False, xanchor="left")
    fig.update_layout(title=f"평가금액 vs {BENCH_LABEL} (시작 = 100) · 점선 왼쪽은 표본 외 재현(replay)", yaxis_title="지수")
    fig.show()
    dd = eq["equity"] / eq["equity"].cummax() - 1
    fig = go.Figure(go.Scatter(x=eq["date"], y=dd * 100, fill="tozeroy", line=dict(width=2, color=DOWN),
                               fillcolor="rgba(37,125,224,0.10)", name="낙폭"))
    fig.update_layout(title=f"고점 대비 낙폭 (최대 {dd.min():.1%})", yaxis_title="%", showlegend=False, height=260)
    fig.show()'''),
    md("## 4. 체결 내역"),
    code(r'''tr = pd.read_csv(OUT / "paper" / "trades.csv") if (OUT / "paper" / "trades.csv").exists() else pd.DataFrame()
if len(tr):
    sells = tr[tr.side == "SELL"]
    if len(sells):
        display(Markdown(f"청산 {len(sells)}건 · 승률 {(sells.pnl > 0).mean():.0%} · 실현손익 합계 {usd(sells.pnl.sum())} · "
                         f"평균 보유 {sells.held_days.mean():.1f}거래일"))
    display(tr.tail(25).iloc[::-1].style.format({"price": "{:,.2f}", "cost": "{:,.2f}", "pnl": "{:,.2f}", "return": "{:+.2%}"}))'''),
    md("## 5. 오늘의 신호와 점수 구성\n점수 = 모델 예측 + 팩터·뉴스 보정. 막대는 보정 항목별 기여(5거래일 수익률 %)입니다."),
    code(r'''sig = read_json(OUT / "signals" / "latest.json")
if sig:
    display(Markdown(f"**{sig['decision_date']} 미국장 개장 전 신호** · 투자비중 {sig['exposure']:.0%} · "
                     f"매수 {', '.join(sig['orders']['buy']) or '없음'} · 매도 {', '.join(sig['orders']['sell']) or '없음'}"))
    rk = pd.DataFrame(sig["ranking"])
    display(rk[["name", "ticker", "score", "ml", "overlay", "action"]]
            .rename(columns={"name": "종목", "score": "점수", "ml": "모델", "overlay": "보정", "action": "제안"})
            .style.format({"점수": "{:+.2%}", "모델": "{:+.2%}", "보정": "{:+.2%}"}))
    contrib = pd.DataFrame([r["contributions"] for r in sig["ranking"]], index=[r["name"] for r in sig["ranking"]]).fillna(0)
    if contrib.abs().to_numpy().sum() > 0:
        fig = go.Figure()
        for i, col in enumerate(contrib.columns[:8]):
            fig.add_bar(y=contrib.index, x=contrib[col] * 100, name=col, orientation="h", marker_color=PALETTE[i % 8])
        fig.update_layout(barmode="relative", title="팩터·뉴스 보정 기여 (%)", height=40 + 22 * len(contrib), xaxis_title="%")
        fig.show()
    else:
        print("아직 뉴스 기반 팩터 전망이 모두 0입니다 (보정 기여 없음).")'''),
    md("## 6. 계수 조정 이력 (뉴스 → 팩터 전망, 2일마다)"),
    code(r'''hist = sorted((OUT / "coefficients" / "history").glob("*.json"))
rows = []
for p in hist:
    h = read_json(p)
    for fid, v in h["state"]["factors"].items():
        rows.append({"date": h["adjusted_at"][:10], "factor": fid, "outlook": v["outlook"], "multiplier": v["multiplier"]})
    rows.append({"date": h["adjusted_at"][:10], "factor": "risk_off", "outlook": h["state"]["risk_off"], "multiplier": np.nan})
if rows:
    df = pd.DataFrame(rows)
    piv = df.pivot_table(index="factor", columns="date", values="outlook")
    fig = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=piv.index, zmin=-1, zmax=1, zmid=0,
                               colorscale=[[0, DOWN], [0.5, "#efefef"], [1, UP]], colorbar=dict(title="전망"),
                               hovertemplate="%{y}<br>%{x}<br>전망 %{z:+.2f}<extra></extra>"))
    fig.update_layout(title="팩터 전망 변화 (−1 하락 ~ +1 상승 · risk_off는 0~1)", height=60 + 28 * len(piv))
    fig.show()
    display(piv.round(2))
else:
    print("아직 조정 이력이 없습니다. 뉴스 요약이 쌓이면 2일마다 기록됩니다.")
log = OUT / "coefficients" / "CHANGELOG.md"
if log.exists():
    display(Markdown("\n".join(log.read_text(encoding="utf-8").splitlines()[-40:])))'''),
    md("## 7. 최신 뉴스 요약"),
    code(r'''news = sorted((HOME / "news").glob("**/*.md"))
if news:
    display(Markdown(f"`{news[-1].relative_to(HOME)}`\n\n" + news[-1].read_text(encoding="utf-8")))
else:
    print("뉴스 요약이 아직 없습니다 (Claude 예약 작업 설정 후 매일 07:30·20:30 KST 생성).")'''),
]

DATA = [
    md("# 🗂️ 데이터 점검\n수집된 시세·거시 데이터의 범위와 결측, 주요 지표 흐름, 팩터 간 상관을 확인합니다."),
    code(SETUP),
    code(STYLE),
    md("## 1. 데이터 수집 (필요할 때만)\n`RUN_COLLECT = True`로 바꾸면 증분 수집합니다 (처음은 2~5분)."),
    code(r'''RUN_COLLECT = False
from stockai import config
from stockai.collect import collect
settings = config.load(HOME)
if RUN_COLLECT or not settings.paths.db.exists():
    rep = collect(settings, progress=lambda m, f: print(f"[{f*100:5.1f}%] {m}"))
    print("성공", len(rep["ok"]), "실패", rep["failed"], "건너뜀", rep["skipped"])'''),
    md("## 2. 저장 범위"),
    code(r'''from stockai.store import Store
store = Store(settings.paths.db)
cov = store.coverage()
reg = settings.registry()
cov["이름"] = cov["id"].map(lambda k: reg.get(k, {}).get("label", k))
cov["출처"] = cov["id"].map(lambda k: reg.get(k, {}).get("source", "?"))
cov["지연(일)"] = cov["id"].map(lambda k: reg.get(k, {}).get("lag", None))
display(cov[["id", "이름", "출처", "first", "last", "rows", "지연(일)", "last_error"]].sort_values(["출처", "id"]))
missing = [k for k in reg if k not in set(cov["id"])]
print("아직 없는 시리즈:", missing or "없음")'''),
    md("## 3. 주요 지표 (작은 차트 여러 개, 최근 3년)"),
    code(r'''from plotly.subplots import make_subplots
from stockai.features import load_values
ids = ["SPX", "NASDAQ", "SOX", "UST10Y", "VIX", "DXY", "HYG", "WTI", "USDKRW"]
fig = make_subplots(rows=3, cols=3, subplot_titles=[reg[i]["label"] for i in ids], vertical_spacing=0.09)
for n, i in enumerate(ids):
    s = load_values(store, reg[i])
    s = s[s.index >= s.index.max() - pd.Timedelta(days=1095)]
    fig.add_scatter(x=s.index, y=s.values, row=n // 3 + 1, col=n % 3 + 1, line=dict(width=2, color=PALETTE[0]), name=reg[i]["label"])
fig.update_layout(height=720, showlegend=False, title="최근 3년")
fig.show()'''),
    md("## 4. 팩터 일간 움직임의 상관 (최근 1년)\n파랑 = 반대로, 빨강 = 같이 움직임."),
    code(r'''fm = OUT / "coefficients" / "factor_moves.csv"
if fm.exists():
    F = pd.read_csv(fm, index_col=0, parse_dates=True).tail(250)
    corr = F.corr()
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, zmid=0,
                               colorscale=[[0, DOWN], [0.5, "#efefef"], [1, UP]],
                               text=corr.round(2).values, texttemplate="%{text}", hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>"))
    fig.update_layout(title="팩터 상관행렬", height=520)
    fig.show()
else:
    print("`stockai coefficients`를 먼저 실행하세요.")'''),
    md("## 5. 학습 데이터셋 요약"),
    code(r'''from stockai.features import build_dataset
ds = build_dataset(settings)
f = ds.frame
print(f"행 {len(f):,} · 피처 {len(ds.feature_cols)}개 · 종목 {f.ticker.nunique()} · 기간 {f.date.min().date()} ~ {f.date.max().date()}")
fam = pd.Series(ds.families).value_counts().rename("피처 수")
display(fam.to_frame())
nan = f[ds.feature_cols].isna().mean().sort_values(ascending=False).head(15).rename("결측 비율")
display(nan.to_frame().style.format("{:.1%}"))'''),
]

TRAIN = [
    md("# 🧠 학습 · 검증 · 대표 계수\n워크포워드(표본 외) 검증으로 모델을 평가하고, 종목별 팩터 민감도(β)와 복합 지표를 확인합니다.\n\n"
       "`RUN_TRAIN = True`면 학습을 다시 실행합니다 (CPU 약 3~6분)."),
    code(SETUP),
    code(STYLE),
    code(r'''RUN_TRAIN = False
from stockai import config
settings = config.load(HOME)
if RUN_TRAIN:
    from stockai.model import train
    from stockai.coefficients import compute_base
    res = train(settings, cv=True)
    compute_base(settings)
    print(res["summary"])
rep = read_json(OUT / "reports" / "train_report.json")
print("리포트:", rep and rep.get("created_at"))'''),
    md("## 1. 검증 구간별 예측력 (IC = 예측과 실제 수익률의 일별 순위상관)\n0 근처면 예측력이 없다는 뜻입니다. 막대 하나 = 약 6개월 표본 외 구간."),
    code(r'''folds = pd.DataFrame(rep["folds"])
fig = go.Figure(go.Bar(x=folds["test_start"] + " ~", y=folds["ic_mean"], marker_color=[UP if v > 0 else DOWN for v in folds["ic_mean"]],
                       text=folds["ic_mean"].map(lambda v: f"{v:+.3f}"), textposition="outside", width=0.5))
fig.add_hline(y=0.02, line=dict(dash="dash", width=1.5, color=MUTED), annotation_text="검증 기준 0.02")
fig.update_layout(title=f"표본 외 IC · 전체 평균 {rep['oos']['ic_mean']:+.4f} (t={rep['oos']['ic_tstat']:.2f})", yaxis_title="IC", showlegend=False)
fig.show()
display(folds[["fold", "test_start", "test_end", "ic_mean", "ic_tstat", "hit_rate", "top3_spread"]].round(4))
print("부스팅만:", round(rep["oos_hgb"]["ic_mean"], 4), " 릿지만:", round(rep["oos_ridge"]["ic_mean"], 4))'''),
    md("## 2. 표본 외 백테스트 (비용 포함) vs 균등보유 vs S&P 500"),
    code(r'''eq = pd.read_csv(OUT / "reports" / "cv_equity.csv", index_col=0, parse_dates=True)
fig = go.Figure()
for col, name, color in [("equity", "전략", PALETTE[0]), ("equal_weight", "관심종목 균등보유", PALETTE[1]), ("benchmark", BENCH_LABEL, MUTED)]:
    fig.add_scatter(x=eq.index, y=100 * eq[col] / eq[col].iloc[0], name=name, line=dict(width=2, color=color))
fig.update_layout(title="표본 외 누적 성과 (시작 = 100)", yaxis_title="지수")
fig.show()
bt = rep["backtest"]
display(pd.DataFrame({k: bt[k] for k in ("strategy", "equal_weight", "benchmark")}).T.rename(index={"strategy": "전략", "equal_weight": "균등보유", "benchmark": BENCH_LABEL}).round(3))
print("거래 수", bt["trades"], "· 승률", bt["win_rate"])'''),
    md("## 3. 모델이 의존하는 데이터 그룹 (최근 검증 구간, 그룹을 섞었을 때 IC 감소)"),
    code(r'''imp = pd.DataFrame(rep["family_importance"]["families"]).T.sort_values("ic_drop")
fig = go.Figure(go.Bar(y=imp.index, x=imp["ic_drop"], orientation="h", marker_color=PALETTE[0], width=0.6,
                       text=imp["ic_drop"].map(lambda v: f"{v:+.4f}"), textposition="outside"))
fig.update_layout(title="그룹 중요도 (IC 감소량)", height=80 + 26 * len(imp), xaxis_title="IC 감소", showlegend=False)
fig.show()
display(pd.Series(rep["ridge_family_weight"]).rename("릿지 가중치 비중").to_frame().style.format("{:.1%}"))'''),
    md("## 4. 대표 계수: 종목별 팩터 민감도 β\n팩터가 하루 1σ 움직일 때 종목의 하루 수익률 반응(%). 빨강 = 같이 오름, 파랑 = 반대."),
    code(r'''base = read_json(OUT / "coefficients" / "base.json")
B = pd.DataFrame({v["name"]: v["betas"] for v in base["sensitivities"].values()}).T
labels = {k: v["label"] for k, v in base["factors"].items()}
B = B.rename(columns=labels)
m = np.nanmax(np.abs(B.values))
fig = go.Figure(go.Heatmap(z=B.values, x=B.columns, y=B.index, zmin=-m, zmax=m, zmid=0,
                           colorscale=[[0, DOWN], [0.5, "#efefef"], [1, UP]], text=B.round(2).values, texttemplate="%{text}",
                           hovertemplate="%{y} · %{x}<br>β %{z:+.2f}%<extra></extra>"))
fig.update_layout(title=f"팩터 민감도 β (최근 {base['sensitivities'][next(iter(base['sensitivities']))]['obs']}거래일)", height=120 + 26 * len(B))
fig.show()
r2 = pd.Series({v["name"]: v["r2"] for v in base["sensitivities"].values()}).sort_values()
display(r2.rename("거시 설명력 R²").to_frame().style.format("{:.0%}"))'''),
    md("## 5. 복합 지표 흐름 (0~100)"),
    code(r'''from plotly.subplots import make_subplots
comp = pd.read_csv(OUT / "coefficients" / "composites.csv", index_col=0, parse_dates=True)
names = {k: v["label"] for k, v in base["composites"].items()}
fig = make_subplots(rows=len(comp.columns), cols=1, shared_xaxes=True, subplot_titles=[names.get(c, c) for c in comp.columns], vertical_spacing=0.06)
for i, c in enumerate(comp.columns):
    fig.add_scatter(x=comp.index, y=comp[c], row=i + 1, col=1, line=dict(width=2, color=PALETTE[0]), name=names.get(c, c))
    fig.add_hline(y=50, line=dict(width=1, color="#c2c2c2"), row=i + 1, col=1)
fig.update_layout(height=200 * len(comp.columns), showlegend=False, title="복합 지표 (50 = 3년 평균 수준)")
fig.show()
display(pd.DataFrame(base["composites"]).T[["label", "value", "change_20d", "as_of"]])'''),
]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, cells in [("01_data_check.ipynb", DATA), ("02_train_and_coefficients.ipynb", TRAIN),
                        ("03_trading_monitor.ipynb", MONITOR)]:
        nbf.write(notebook(cells), OUT / name)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
