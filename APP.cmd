@echo off
rem StockAI 데스크톱 앱 실행 (소스에서 바로 실행, 콘솔 창 없음)
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
  start "" ".venv\Scripts\pythonw.exe" -m stockai.app.main
) else if exist "dist\StockAI.exe" (
  start "" "dist\StockAI.exe"
) else (
  echo 먼저 SETUP.cmd 를 실행하세요.
  pause
)
