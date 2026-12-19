from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockai import config
from stockai.store import Store

ROOT = Path(__file__).resolve().parents[1]


def synthetic_ohlcv(dates: pd.DatetimeIndex, seed: int, start: float = 100.0, vol: float = 0.015) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = start * np.exp(np.cumsum(rng.normal(0.0003, vol, len(dates))))
    open_ = close * np.exp(rng.normal(0, vol / 3, len(dates)))
    high = np.maximum(open_, close) * (1 + abs(rng.normal(0, vol / 2, len(dates))))
    low = np.minimum(open_, close) * (1 - abs(rng.normal(0, vol / 2, len(dates))))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "adj_close": close,
                         "volume": rng.integers(1_000, 100_000, len(dates)).astype(float)}, index=dates)


@pytest.fixture()
def home(tmp_path: Path) -> Path:
    """A small project: 4 stocks + a few market/macro series, ~3 years of synthetic data."""
    shutil.copyfile(ROOT / "config.toml", tmp_path / "config.toml")
    text = (tmp_path / "config.toml").read_text(encoding="utf-8")
    stocks = '''stocks = [
    { ticker = "AAA", name = "에이", sector = "테스트" },
    { ticker = "BBB", name = "비", sector = "테스트" },
    { ticker = "CCC", name = "씨", sector = "테스트" },
    { ticker = "DDD", name = "디", sector = "테스트" },
]'''
    text = text.replace('stocks_file = "universe/sp500.csv"', stocks)
    # the order step on, in mock mode, whatever the project's own [broker] says (the public copy ships it off)
    text = re.sub(r'(?ms)^(\[broker\]\n.*?^)enabled = (?:true|false)', r'\1enabled = true', text, count=1)
    text = re.sub(r'(?m)^mode = "(?:live|mock)"', 'mode = "mock"', text, count=1)
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")
    s = config.load(tmp_path)
    store = Store(s.paths.db)
    days = pd.bdate_range("2022-01-03", "2024-12-31")
    for i, t in enumerate(s.tickers):
        store.upsert_ohlcv(t, synthetic_ohlcv(days, seed=i))
    for j, m in enumerate(s.market):
        df = synthetic_ohlcv(days, seed=100 + j, start=50.0)
        if m["kind"] == "rate":
            level = 4 + np.cumsum(np.random.default_rng(j).normal(0, 0.03, len(df)))
            for col in ("open", "high", "low", "close", "adj_close"):
                df[col] = level
        store.upsert_ohlcv(m["id"], df)
    for k, f in enumerate(s.cfg.get("fred", [])):
        idx = pd.date_range("2022-01-01", "2024-12-31", freq="MS" if f["kind"].startswith("monthly") else "B")
        vals = 100 + np.cumsum(np.random.default_rng(200 + k).normal(0, 0.5, len(idx)))
        store.upsert_series(f["id"], pd.Series(vals, index=idx))
    return tmp_path


@pytest.fixture()
def settings(home):
    return config.load(home)
