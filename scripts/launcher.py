"""PyInstaller entry point for StockAI.exe (keeps the package's relative imports working)."""

import sys

from stockai.app.main import main

if __name__ == "__main__":
    sys.exit(main())
