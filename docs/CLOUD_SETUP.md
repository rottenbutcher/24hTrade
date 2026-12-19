# 무료 클라우드 설정 가이드 (미국 주식)

컴퓨터를 꺼 두어도 미국장 거래일마다 자동으로 돌아가게 하는 방법입니다. 추가 비용은 0원입니다. 필요한 것은 GitHub 계정(무료)과 Claude 유료 구독(Pro 이상)뿐이며,
Claude 예약 작업은 토큰당 요금이 아니라 **구독 사용량에서 차감**됩니다 (아래 2장 '사용량').

```
 한국시간  07:30                         20:30                21:30                 22:30~23:30
          Claude 예약 작업 (am)          Claude 예약 작업 (pm)  GitHub Actions daily   미국장 개장
          미국장 마감 후 뉴스 요약        개장 전 뉴스 요약       ① 수집                 → 본인이 증권사 앱에서
          news/YYYY-MM-DD-am.*          news/...-pm.*          ② 어제 신호 모의 정산    직접 주문 (선택)
                                                               ③ 주 1회 재학습
                                                               ④ 2일마다 뉴스로 계수 보정
                                                               ⑤ 오늘 밤 신호 → outputs/
                                                                     │ git commit
                       데스크톱 앱 "클라우드 동기화"(git pull)  ·  Colab/Jupyter 노트북  ◄──┘
```

- 미국 정규장: 09:30–16:00 ET = **23:30–06:00 KST** (미국 서머타임 3~11월에는 22:30–05:00 KST).
- 일일 작업은 18:17 KST에 실행하고 20:17·21:47 KST에 예비 실행합니다(이미 신호가 있으면 건너뜀). 이 시각엔 같은 날 아시아 장은 끝나 있고,
  유럽 장은 진행 중(전날 값 사용), 미국은 전날 종가까지 확정입니다.
- 모의 정산을 장 마감 직후가 아니라 **다음 날 일일 작업**에서 하는 이유: Yahoo가 마감 후 몇 시간 동안 개별 종목
  종가를 비워 둘 때가 있어서입니다 (설치 중에도 실제로 확인됨).

| 구성 요소 | 무료 한도 | 이 프로젝트 사용량 |
|---|---|---|
| GitHub 비공개 저장소 + Actions | 월 2,000분, 캐시 10GB | 약 350분/월 (평일 1회 × 22일 × ~3분 + 주간 자동 연구 4회 × ~50분), 캐시 ~40MB |
| Claude 예약 작업 (리서치 프리뷰) | 구독 사용량에서 차감, 토큰당 과금 없음. 예약 실행은 시간당 100회까지 | 하루 2회 × 회당 약 5~10분 |
| Google Colab (선택) | 무료 | 노트북 확인용 |

## 1. GitHub 저장소 만들기 (비공개)

1. github.com → **New repository** → 이름 `stock-ai`, **Private** 선택 (신호·모의 계좌가 공개되지 않도록).
2. 이 폴더(`stock-ai`)에서:

   ```powershell
   git init -b main
   git add .
   git commit -m "StockAI 초기 버전"
   git remote add origin https://github.com/<내 아이디>/stock-ai.git
   git push -u origin main
   ```

   `.gitignore`가 `data/`(시세 DB)·`models/`·`.env`를 제외하므로 비밀값과 큰 파일은 올라가지 않습니다.
3. 저장소 **Settings → Actions → General → Workflow permissions**를 **Read and write**로 바꿉니다 (결과 커밋용).
4. **Actions** 탭 → `daily` → **Run workflow**로 한 번 수동 실행합니다.
   첫 실행은 2005년부터 전체 수집 + 모델 학습 때문에 15~20분 걸리고, 이후엔 캐시를 써서 5~7분입니다.

API 키는 필요 없습니다 (Yahoo·FRED 모두 무료·무키).

### 워크플로 정리

| 파일 | 언제 (KST) | 하는 일 |
|---|---|---|
| `daily.yml` | 월~금 21:30 | 수집 → 지난 신호 모의 정산 → (7일마다) 재학습·계수 재계산 → (2일마다) 뉴스 보정 → 오늘 밤 신호 |
| `weekly-research.yml` | 토 10:00 | 자동 연구: 새 전략 탐색 → 시험 횟수 보정 → 잠금 보류구간 검증 → 통과 시 챔피언 교체 → 재학습 (`docs/RESEARCH.md`) |
| `tests.yml` | 코드 push 시 | ruff + pytest |

GitHub 예약 실행은 서버가 붐비면 몇 분~수십 분 늦을 수 있습니다. 신호 파일의 `generated_at`과
`session_open`(개장 시각)을 앱에서 확인할 수 있습니다. 미국 휴장일 신호는 다음 정산 때 자동으로 건너뜁니다.

## 2. Claude 뉴스 요약 예약 작업 (하루 2회)

Claude Code의 **클라우드 예약 작업**이 저장소를 내려받아 웹 검색으로 뉴스를 모으고, `news/`에 md와 json을 커밋합니다.

1. claude.ai/code 에서 GitHub 계정을 연결하고 `stock-ai` 저장소 접근을 허용합니다 (Claude GitHub App).
2. 예약 작업을 2개 만듭니다 — 웹 화면의 예약 작업 메뉴, 또는 Claude Code에서 `/schedule` 명령:

   | 이름 | 일정 (KST) | cron (UTC로 입력해야 하는 경우) | 내용 |
   |---|---|---|---|
   | 뉴스 요약 am | 매일 07:30 | `30 22 * * *` | 방금 끝난 미국장·실적 |
   | 뉴스 요약 pm | 매일 20:30 | `30 11 * * *` | 아시아·유럽·미국 선물, 오늘 밤 일정 |

3. 두 작업 모두 프롬프트에 **`routines/news_digest.md`의 `---` 아래 내용**을 붙여 넣고, 모델은 **Haiku**로 고르고, 저장소로 `stock-ai`를 고릅니다.
4. 예약 작업은 기본적으로 `claude/`로 시작하는 브랜치에만 push합니다. 20:30 요약이 21:30 신호에 반영되려면
   `main`에 바로 들어가야 하므로, 작업 설정에서 **Allow unrestricted branch pushes**를 켭니다.
   - 켜고 싶지 않다면: 그대로 두고 `claude/` 브랜치를 가끔 직접 병합해도 됩니다 (이 경우 보정이 늦게 반영됨).
5. 한 번 **지금 실행**해서 `news/YYYY/MM/` 아래 두 파일이 생기는지 확인합니다. 형식이 틀리면 프롬프트 안의
   검증 명령(`python -m stockai.news ...`)이 실패하므로 커밋되지 않습니다.

### 네트워크

웹 검색(WebSearch)은 Anthropic 쪽에서 실행되므로 기본 환경에서도 됩니다. 하지만 기본 클라우드 환경은 네트워크가
**Limited**(패키지 저장소·GitHub 등만 허용)라서, 뉴스 페이지를 직접 여는 WebFetch는 403/ENOTFOUND로 막힐 수 있습니다.
작업의 **Cloud environment → 설정 → Allowed domains**에 자주 쓰는 출처를 추가하세요 (Allow package managers는 켠 채로):

```
federalreserve.gov
bls.gov
bea.gov
fred.stlouisfed.org
sec.gov
apnews.com
reuters.com
cnbc.com
marketwatch.com
finance.yahoo.com
```

도메인 추가 없이 두어도 작업은 검색 결과만으로 요약을 만듭니다 (프롬프트에 '열리지 않는 사이트는 건너뜀'이 들어 있음).

### 사용량 (토큰) — 최소 모드

프롬프트(`routines/news_digest.md`)는 사용량을 줄이도록 짜여 있습니다: 도구 호출 4단계, 웹 검색 8회 이내,
페이지 열기 2개 이내, 요약 500단어 이내, 설정 파일을 읽지 않도록 팩터·종목 목록을 프롬프트에 직접 넣음.
예약 작업 모델은 가장 가벼운 **Haiku**로 둡니다 (요약 품질이 부족하면 Sonnet으로 올리기).

| 항목 (추정) | 1회 | 한 달 (하루 2회 × 30일 = 60회) |
|---|---|---|
| 입력 토큰 (매 턴 대화를 다시 읽음, 대부분 캐시) | 약 25만~40만 | 약 1,500만~2,400만 |
| 출력 토큰 | 약 4천~8천 | 약 24만~48만 |
| 웹 검색 | 8회 이내 | 480회 이내 |

- 구독에서는 이 양이 **사용량 게이지**로 차감될 뿐 따로 청구되지 않습니다. 같은 토큰이라도 가벼운 모델일수록
  게이지가 덜 줄어듭니다. 한도에 닿으면 다음 사용량 창까지 실행이 거절됩니다 (사용량 크레딧을 켠 경우에만 초과분 과금).
  실제 차감량은 첫 실행 뒤 claude.ai/settings/usage 에서 확인하세요. 위 숫자는 추정입니다.
- 참고로 API 요금으로 환산하면 Haiku 5.5 기준 회당 약 $0.1(대부분 웹 검색료, 월 ~$5), Sonnet 5.5 기준 회당 약 $0.3(월 ~$16)입니다.
- 더 줄이려면: 주말엔 am 1회만, 또는 하루 1회(pm)만. 뉴스 요약이 없어도 시스템은 그대로 돌아갑니다 (계수 보정만 멈춤).

보정은 `daily`의 계수 조정 단계에서 이뤄지고, 마지막 보정 후 2일(48시간, 3시간 여유)이 지나야만 다시 바뀝니다.
최근 3일 이내 요약을 신뢰도·최신성(반감기 24시간) 가중 평균해 쓰며, 한 번에 움직일 수 있는 폭이 정해져 있습니다
(`config.toml`의 `[adjust]`). 모든 변경은 `outputs/coefficients/CHANGELOG.md`와 `history/`에 남습니다.

## 3. 결과 확인

- **데스크톱 앱**: 이 폴더를 `git clone`해 두고 앱에서 **클라우드 동기화**를 누르면 `git pull`로 최신 신호·체결·뉴스를
  가져옵니다. 차트 데이터는 **데이터 새로고침**으로 로컬 DB를 갱신합니다.
- **Colab**: <https://colab.research.google.com> → GitHub 탭에서 `notebooks/03_trading_monitor.ipynb` 열기.
  첫 셀의 `REPO_URL`을 내 저장소로 바꾸고, 비공개 저장소라면 Colab 왼쪽 🔑(보안 비밀)에 `GITHUB_TOKEN`을 추가합니다
  (GitHub → Settings → Developer settings → Fine-grained token, 이 저장소의 **Contents: Read-only**만).
- **로컬 Jupyter/VS Code**: `notebooks/` 폴더의 노트북을 열고 커널로 `StockAI (.venv)`를 선택.

## 4. 나중에: 실제 주문 자동화가 필요해지면

미래에셋증권·카카오페이증권 모두 앱에서 미국 주식을 거래할 수 있지만, 개인용 **공개 주문 API는 확인되지 않아**
자동 주문을 연결할 수 없습니다. 자동화를 원하면:

1. 해외주식 모의투자 API가 있는 증권사(예: 한국투자증권 KIS Developers)나 미국 브로커 API에서 **모의 계좌**부터 연결
2. 주문을 내는 코드는 GitHub Actions가 아니라 본인 PC나 Oracle Cloud Always Free VM처럼 키를 직접 관리하는 곳에서 실행
3. 검증 게이트를 통과하고, 모의투자 성과가 수개월 이상 쌓인 뒤에만 실계좌를 고려

API 키·계좌번호는 절대 저장소에 커밋하지 말고 `.env` 또는 GitHub Secrets에만 두세요.

## 문제 해결

| 증상 | 확인 |
|---|---|
| Actions에서 push 실패 | Workflow permissions가 **Read and write**인지 |
| 최근 하루치 종가가 없음 | Yahoo가 아직 종가를 안 채운 것. 다음 실행에서 최근 10일을 다시 받아 자동 보정 |
| FRED 수집 실패 | 일시적 차단일 수 있음. 다음 실행에서 자동 재시도(증분 수집) |
| 신호가 비어 있음 | 수집된 최신일이 너무 오래됐는지 `python -m stockai.cli coverage` |
| 뉴스가 보정에 반영 안 됨 | `outputs/coefficients/current.json`의 `last_adjusted_at`(2일 간격), 요약 신뢰도가 0.3 미만인지, 요약이 `claude/` 브랜치에만 있는지 |
| 뉴스 작업이 사이트를 못 엶 (403·ENOTFOUND) | 클라우드 환경 네트워크가 Limited. 위 '네트워크'처럼 도메인 추가 |
| 뉴스 작업이 "usage limit"로 멈춤 | 구독 사용량 소진. 사용량 창이 다시 열리면 다음 예약부터 정상 실행 |
| 캐시가 사라짐 | 7일 이상 실행이 없으면 GitHub가 캐시를 지움 → 다음 실행이 전체 수집·학습 (15~20분) |
