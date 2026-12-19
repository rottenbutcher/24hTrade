"""Desktop entry point (also the PyInstaller exe entry).

Starts the local API on 127.0.0.1 and opens it in a native window (pywebview / Edge WebView2).
Falls back to the default browser if the native window cannot start.
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
import webbrowser
from pathlib import Path

from .. import config
from .server import start_server


def _setup_logging(home: Path) -> Path:
    logs = home / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_file = logs / "app.log"
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8")],
    )
    return log_file


def _browser_fallback(url: str) -> None:
    webbrowser.open(url)
    try:
        import tkinter as tk

        root = tk.Tk()
        root.title("StockAI")
        root.geometry("360x120")
        tk.Label(root, text=f"브라우저에서 실행 중입니다.\n{url}\n이 창을 닫으면 종료됩니다.", pady=20).pack()
        root.mainloop()
    except Exception:
        while True:  # headless: keep serving until killed
            time.sleep(3600)


def _ensure_streams() -> None:
    """pythonw.exe and the windowed exe have no console: give libraries somewhere harmless to write."""
    import os

    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115


def _fatal(message: str) -> None:
    logging.error(message)
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, "StockAI", 0x10)
    else:
        print(message, file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    _ensure_streams()
    try:
        return _run(argv)
    except SystemExit:
        raise
    except Exception as exc:
        logging.exception("startup failed")
        _fatal(f"StockAI를 시작하지 못했습니다.\n\n{type(exc).__name__}: {exc}")
        return 1


def _run(argv: list[str] | None) -> int:
    parser = argparse.ArgumentParser(prog="StockAI")
    parser.add_argument("--browser", action="store_true", help="기본 브라우저로 열기")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--home", help="프로젝트 폴더")
    parser.add_argument("--serve-only", action="store_true", help="창 없이 서버만 실행 (테스트용)")
    args = parser.parse_args(argv)

    settings = config.load(args.home)
    log_file = _setup_logging(settings.paths.home)
    httpd, url = start_server(settings, args.port)
    (settings.paths.home / "logs" / "app_url.txt").write_text(url, encoding="utf-8")
    logging.info("serving %s (home=%s)", url, settings.paths.home)
    if args.serve_only:
        print(url, flush=True)
        threading.Event().wait()
        return 0
    if args.browser:
        _browser_fallback(url)
        return 0
    try:
        import webview

        webview.create_window("StockAI 미국 주식 흐름 뷰어", url, width=1480, height=920, min_size=(1100, 680),
                              background_color="#0b0b0b", text_select=True)
        webview.start()
    except Exception as exc:
        logging.exception("native window failed, using browser: %s", exc)
        _browser_fallback(url)
    finally:
        httpd.shutdown()
    logging.info("closed (log: %s)", log_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
