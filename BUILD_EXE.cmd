@echo off
chcp 65001 >nul
rem dist\StockAI.exe 를 만듭니다 (2~4분).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo 먼저 SETUP.cmd 를 실행하세요.
  pause
  exit /b 1
)
.venv\Scripts\python.exe scripts\build_exe.py
pause
