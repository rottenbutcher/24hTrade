"""SQLite storage for daily bars (stocks, indices, FX, commodities) and single-value series (FRED, ECOS).

Dates are stored as ISO ``YYYY-MM-DD`` strings in the series' own calendar (exchange-local date).
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS ohlcv (
    ticker TEXT NOT NULL, date TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL, adj_close REAL, volume REAL,
    PRIMARY KEY (ticker, date)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS series (
    series_id TEXT NOT NULL, date TEXT NOT NULL, value REAL,
    PRIMARY KEY (series_id, date)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS actions (
    ticker TEXT NOT NULL, date TEXT NOT NULL, dividend REAL, split REAL,
    PRIMARY KEY (ticker, date)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS fetch_log (
    key TEXT PRIMARY KEY, source TEXT, last_success TEXT, last_error TEXT, rows INTEGER
);
CREATE TABLE IF NOT EXISTS symbols (
    key TEXT PRIMARY KEY, symbol TEXT NOT NULL
) WITHOUT ROWID;
"""

OHLCV_COLS = ["open", "high", "low", "close", "adj_close", "volume"]


class Store:
    # Withholding on US dividends for the account holder (15 % for a Korean resident under the treaty).
    # Total-return prices credit dividends net of it. Set from [universe].dividend_tax by config.load.
    dividend_tax: float = 0.15
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.path, timeout=60)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            yield con
            con.commit()
        finally:
            con.close()

    # Writes ----------------------------------------------------------------
    def upsert_ohlcv(self, ticker: str, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        frame = df.copy()
        frame.index = pd.to_datetime(frame.index).strftime("%Y-%m-%d")
        rows = [
            (ticker, d, *[None if pd.isna(v) else float(v) for v in vals])
            for d, vals in zip(frame.index, frame[OHLCV_COLS].itertuples(index=False, name=None), strict=True)
        ]
        with self.connect() as con:
            con.executemany(
                "INSERT OR REPLACE INTO ohlcv (ticker,date,open,high,low,close,adj_close,volume) "
                "VALUES (?,?,?,?,?,?,?,?)",
                rows,
            )
        return len(rows)

    def upsert_series(self, series_id: str, values: pd.Series) -> int:
        if values is None or values.empty:
            return 0
        values = values.dropna()
        idx = pd.to_datetime(values.index).strftime("%Y-%m-%d")
        rows = [(series_id, d, float(v)) for d, v in zip(idx, values.to_numpy(), strict=True)]
        with self.connect() as con:
            con.executemany("INSERT OR REPLACE INTO series (series_id,date,value) VALUES (?,?,?)", rows)
        return len(rows)

    def delete_ohlcv_from(self, ticker: str, first_date: str) -> int:
        with self.connect() as con:
            cur = con.execute("DELETE FROM ohlcv WHERE ticker=? AND date>=?", (ticker, first_date))
            return cur.rowcount

    def log_fetch(self, key: str, source: str, rows: int = 0, error: str | None = None) -> None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self.connect() as con:
            if error is None:
                con.execute(
                    "INSERT INTO fetch_log (key,source,last_success,last_error,rows) VALUES (?,?,?,NULL,?) "
                    "ON CONFLICT(key) DO UPDATE SET source=excluded.source, last_success=excluded.last_success, "
                    "last_error=NULL, rows=excluded.rows",
                    (key, source, now, rows),
                )
            else:
                con.execute(
                    "INSERT INTO fetch_log (key,source,last_success,last_error,rows) VALUES (?,?,NULL,?,0) "
                    "ON CONFLICT(key) DO UPDATE SET last_error=excluded.last_error",
                    (key, source, f"{now} {error[:300]}"),
                )

    def upsert_actions(self, ticker: str, df: pd.DataFrame) -> int:
        """Dividends (per share, split-adjusted like Yahoo's close) and split ratios from a Yahoo frame."""
        if df is None or df.empty:
            return 0
        div = df["dividends"] if "dividends" in df else pd.Series(0.0, index=df.index)
        spl = df["stock_splits"] if "stock_splits" in df else pd.Series(0.0, index=df.index)
        keep = (div.fillna(0) > 0) | ~spl.fillna(0).isin([0.0, 1.0])
        idx = pd.to_datetime(df.index[keep]).strftime("%Y-%m-%d")
        rows = [(ticker, d, float(v or 0), float(r or 0)) for d, v, r in zip(idx, div[keep], spl[keep], strict=True)]
        with self.connect() as con:
            con.executemany("INSERT OR REPLACE INTO actions (ticker,date,dividend,split) VALUES (?,?,?,?)", rows)
        return len(rows)

    def delete_ticker(self, ticker: str) -> None:
        with self.connect() as con:
            con.execute("DELETE FROM ohlcv WHERE ticker=?", (ticker,))
            con.execute("DELETE FROM actions WHERE ticker=?", (ticker,))
            con.execute("DELETE FROM fetch_log WHERE key IN (?, ?)", (ticker, f"actions:{ticker}"))

    def symbol_of(self, key: str) -> str | None:
        """Source symbol whose bars are stored under ``key`` (None for databases made before this was kept)."""
        with self.connect() as con:
            row = con.execute("SELECT symbol FROM symbols WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_symbol(self, key: str, symbol: str) -> None:
        with self.connect() as con:
            con.execute("INSERT OR REPLACE INTO symbols (key, symbol) VALUES (?, ?)", (key, symbol))

    def has_actions(self, ticker: str) -> bool:
        """True once the full dividend/split history of ``ticker`` has been stored."""
        with self.connect() as con:
            row = con.execute("SELECT last_success FROM fetch_log WHERE key=?", (f"actions:{ticker}",)).fetchone()
        return bool(row and row[0])

    def read_dividends(self, ticker: str) -> pd.Series | None:
        """Gross dividends per share by ex-date, or None if the history has not been backfilled."""
        if not self.has_actions(ticker):
            return None
        with self.connect() as con:
            df = pd.read_sql_query("SELECT date, dividend FROM actions WHERE ticker=? AND dividend>0 ORDER BY date",
                                   con, params=[ticker])
        return pd.Series(df["dividend"].to_numpy(dtype=float), index=pd.to_datetime(df["date"]), name=ticker)

    def read_splits(self, ticker: str) -> pd.Series:
        """Split ratios (new shares per old share) by ex-date."""
        with self.connect() as con:
            df = pd.read_sql_query("SELECT date, split FROM actions WHERE ticker=? AND split>0 AND split<>1 "
                                   "ORDER BY date", con, params=[ticker])
        return pd.Series(df["split"].to_numpy(dtype=float), index=pd.to_datetime(df["date"]), name=ticker)

    # Reads -----------------------------------------------------------------
    def last_date(self, key: str, table: str = "ohlcv") -> str | None:
        col = "ticker" if table == "ohlcv" else "series_id"
        with self.connect() as con:
            row = con.execute(f"SELECT MAX(date) FROM {table} WHERE {col}=?", (key,)).fetchone()
        return row[0] if row and row[0] else None

    def read_ohlcv(self, ticker: str, start: str | None = None) -> pd.DataFrame:
        query = "SELECT date," + ",".join(OHLCV_COLS) + " FROM ohlcv WHERE ticker=?"
        params: list = [ticker]
        if start:
            query += " AND date>=?"
            params.append(start)
        with self.connect() as con:
            df = pd.read_sql_query(query + " ORDER BY date", con, params=params)
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date")

    def read_series(self, series_id: str, start: str | None = None) -> pd.Series:
        query = "SELECT date, value FROM series WHERE series_id=?"
        params: list = [series_id]
        if start:
            query += " AND date>=?"
            params.append(start)
        with self.connect() as con:
            df = pd.read_sql_query(query + " ORDER BY date", con, params=params)
        s = pd.Series(df["value"].to_numpy(dtype=float), index=pd.to_datetime(df["date"]), name=series_id)
        return s

    def coverage(self) -> pd.DataFrame:
        with self.connect() as con:
            a = pd.read_sql_query(
                "SELECT ticker AS id, MIN(date) AS first, MAX(date) AS last, COUNT(*) AS rows FROM ohlcv GROUP BY ticker",
                con,
            )
            b = pd.read_sql_query(
                "SELECT series_id AS id, MIN(date) AS first, MAX(date) AS last, COUNT(*) AS rows "
                "FROM series GROUP BY series_id",
                con,
            )
            log = pd.read_sql_query("SELECT key AS id, last_success, last_error FROM fetch_log", con)
        cov = pd.concat([a.assign(table="ohlcv"), b.assign(table="series")], ignore_index=True)
        return cov.merge(log, on="id", how="outer")
