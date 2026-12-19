@echo off
chcp 65001 >nul
rem StockAI 처음 설치: 가상환경(.venv)을 만들고 패키지를 설치합니다.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  where py >nul 2>nul && (py -3.12 -m venv .venv || py -3 -m venv .venv) || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
  echo [오류] Python 3.11 이상을 설치한 뒤 다시 실행하세요: https://www.python.org/downloads/
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m ensurepip --upgrade >nul 2>nul
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -e ".[app,notebook,build,dev]"
if errorlevel 1 (
  echo [오류] 패키지 설치 실패
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m ipykernel install --user --name stockai --display-name "StockAI (.venv)"
if not exist ".env" copy ".env.example" ".env" >nul
echo.
echo 설치 완료. 다음 순서로 실행하세요:
echo   1) .venv\Scripts\python.exe -m stockai.cli collect   (데이터 수집, 첫 회 1~3분)
echo   2) .venv\Scripts\python.exe -m stockai.cli train     (학습, 약 10분)
echo   3) APP.cmd 또는 BUILD_EXE.cmd
pause
