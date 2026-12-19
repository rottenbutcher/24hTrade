"""Build dist/StockAI.exe with PyInstaller (one file, no console window).

The viewer only needs pandas + sqlite + pywebview (+ yfinance/curl_cffi for the refresh button),
so the training stack (scikit-learn, scipy) and notebook tooling are left out to keep the exe small.
Usage:  .venv\\Scripts\\python.exe scripts\\build_exe.py [--dist DIR]
        --dist: build somewhere else, e.g. while dist\\StockAI.exe is open (Windows locks a running exe)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEP = os.pathsep  # ';' on Windows

EXCLUDES = [
    "sklearn", "scipy", "joblib", "threadpoolctl", "torch", "matplotlib", "IPython", "ipykernel",
    "jupyter_client", "jupyter_core", "nbformat", "nbclient", "plotly", "zmq", "tornado", "pytest",
    "PyQt5", "PyQt6", "PySide2", "PySide6", "notebook", "jedi", "pygments",
]


def main() -> int:
    import PyInstaller.__main__

    dist = Path(sys.argv[sys.argv.index("--dist") + 1]).resolve() if "--dist" in sys.argv else ROOT / "dist"

    icon = ROOT / "assets" / "stockai.ico"
    if not icon.exists():
        import runpy

        runpy.run_path(str(ROOT / "scripts" / "make_icon.py"), run_name="__main__")

    args = [
        str(ROOT / "scripts" / "launcher.py"),
        "--name", "StockAI",
        "--onefile",
        "--windowed",
        "--noconfirm",
        "--clean",
        "--icon", str(icon),
        "--paths", str(ROOT / "src"),
        "--distpath", str(dist),
        "--workpath", str(ROOT / "build"),
        "--specpath", str(ROOT / "build"),
        "--add-data", f"{ROOT / 'src' / 'stockai' / 'app' / 'web'}{SEP}stockai/app/web",
        "--add-data", f"{ROOT / 'config.toml'}{SEP}.",
        "--add-data", f"{ROOT / 'universe'}{SEP}universe",
        "--collect-all", "webview",
        "--collect-all", "curl_cffi",
        "--collect-submodules", "yfinance",
        "--collect-data", "tzdata",          # zoneinfo has no system time-zone database on Windows
        "--collect-submodules", "websockets",  # Yahoo real-time stream (app/live.py)
        "--collect-submodules", "stockai",
        "--hidden-import", "clr",
    ]
    for mod in EXCLUDES:
        args += ["--exclude-module", mod]
    PyInstaller.__main__.run(args)
    exe = dist / "StockAI.exe"
    if exe.exists():
        print(f"\n완료: {exe}  ({exe.stat().st_size / 1e6:.1f} MB)")
        return 0
    print("빌드 실패", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
