"""Configuration loading and project paths.

Resolution order for the project home (where config.toml, data/, outputs/ and news/ live):
1. ``STOCKAI_HOME`` environment variable
2. the first folder containing ``config.toml`` walking up from the current directory
3. the first folder containing ``config.toml`` walking up from the executable (PyInstaller build)
4. ``~/StockAI`` (created on first use, seeded with the bundled default config)
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import tomllib
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cached_property
from pathlib import Path

from . import universe as universe_file
from .store import Store

# Defaults for a US-stock decision made before the 09:30 ET open of day t (override in [timing]):
# Asian sessions dated t close before the US open (lag 0); Europe/US/commodity/FX/crypto bars dated t
# finish after it (lag 1).
REGION_LAG = {"kr": 0, "asia": 0, "europe": 1, "us": 1, "commodity": 1, "fx": 1, "crypto": 1}
# Alignment for factor betas: factor moves dated d are matched with stock returns of session d + shift.
REGION_BETA_SHIFT = {"kr": 0, "asia": 0, "europe": 0, "us": 0, "commodity": 0, "fx": 0, "crypto": 0,
                     "fred": 0, "ecos": 0}


def _bundled_config() -> Path | None:
    base = getattr(sys, "_MEIPASS", None)
    if base and (Path(base) / "config.toml").exists():
        return Path(base) / "config.toml"
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config.toml").exists():
            return parent / "config.toml"
    return None


def _walk_up(start: Path) -> Path | None:
    for folder in [start, *start.parents]:
        if (folder / "config.toml").exists():
            return folder
    return None


def find_home() -> Path:
    env = os.environ.get("STOCKAI_HOME")
    if env:
        return Path(env).expanduser().resolve()
    found = _walk_up(Path.cwd().resolve())
    if found:
        return found
    if getattr(sys, "frozen", False):
        found = _walk_up(Path(sys.executable).resolve().parent)
        if found:
            return found
    home = Path.home() / "StockAI"
    home.mkdir(parents=True, exist_ok=True)
    if not (home / "config.toml").exists():
        bundled = _bundled_config()
        if bundled is None:
            raise FileNotFoundError("config.toml not found and no bundled default available")
        shutil.copyfile(bundled, home / "config.toml")
    return home


@dataclass(frozen=True)
class Paths:
    home: Path
    db: Path
    data: Path
    models: Path
    outputs: Path
    coefficients: Path
    signals: Path
    paper: Path
    news: Path

    @classmethod
    def from_home(cls, home: Path, cfg: dict) -> Paths:
        db = home / cfg.get("data", {}).get("db", "data/market.sqlite")
        outputs = home / "outputs"
        return cls(
            home=home,
            db=db,
            data=db.parent,
            models=home / "models",
            outputs=outputs,
            coefficients=outputs / "coefficients",
            signals=outputs / "signals",
            paper=outputs / "paper",
            news=home / "news",
        )

    def ensure(self) -> Paths:
        for p in (self.data, self.models, self.coefficients, self.signals, self.paper, self.news):
            p.mkdir(parents=True, exist_ok=True)
        return self


@dataclass
class Settings:
    cfg: dict
    paths: Paths

    # Convenience accessors -------------------------------------------------
    @cached_property
    def universe_rows(self) -> list[dict]:
        """Every stock recorded in the universe, current and former members, with membership dates: the rows
        of ``[universe].stocks_file`` (e.g. universe/sp500.csv) when set, else the inline ``stocks`` list."""
        return universe_rows(self.cfg, self.paths.home)

    @property
    def stocks(self) -> list[dict]:
        """Current members: what the strategies may buy, the collector downloads and the app lists."""
        return [s for s in self.universe_rows if not s.get("removed")]

    @property
    def tickers(self) -> list[str]:
        return [s["ticker"] for s in self.stocks]

    @property
    def active_tickers(self) -> list[str]:
        """Current members plus stocks removed in the last 60 days: still collected and priced so a position in
        a stock that just left the index can be sold at a real price."""
        cutoff = (date.today() - timedelta(days=60)).isoformat()
        return list(dict.fromkeys(s["ticker"] for s in self.universe_rows
                                  if not s.get("removed") or s["removed"] >= cutoff))

    @property
    def history_tickers(self) -> list[str]:
        """Current and former members (training rows of a former member end at its removal date)."""
        return list(dict.fromkeys(s["ticker"] for s in self.universe_rows))

    @cached_property
    def membership(self) -> dict[str, list[tuple]]:
        """ticker -> [(added, removed)] membership periods (None = open-ended)."""
        return universe_file.membership(self.universe_rows)

    @property
    def etfs(self) -> list[dict]:
        """ETFs the rule-based strategies may trade (not used as model training rows)."""
        return list(self.cfg.get("universe", {}).get("etfs", []))

    @property
    def tradeables(self) -> list[str]:
        """Every symbol a strategy may hold or still has to sell: the stock universe, then the ETFs."""
        out = self.active_tickers
        out += [e["ticker"] for e in self.etfs if e["ticker"] not in out]
        return out

    @property
    def market(self) -> list[dict]:
        return list(self.cfg.get("market", []))

    @property
    def universe(self) -> dict:
        return dict(self.cfg.get("universe", {}))

    @property
    def benchmark(self) -> str:
        return self.universe.get("benchmark", "SPX")

    @property
    def currency(self) -> str:
        return self.universe.get("currency", "USD")

    @property
    def region_lag(self) -> dict[str, int]:
        return {**REGION_LAG, **self.cfg.get("timing", {}).get("region_lag", {})}

    @property
    def beta_shift(self) -> dict[str, int]:
        return {**REGION_BETA_SHIFT, **self.cfg.get("timing", {}).get("beta_shift", {})}

    def registry(self) -> dict[str, dict]:
        """Every series the system knows, keyed by id, with source, kind and availability lag."""
        reg: dict[str, dict] = {}
        lags, shifts = self.region_lag, self.beta_shift
        stock_region = self.universe.get("region", "us")
        names = {s["ticker"]: s.get("name") or s["ticker"] for s in self.universe_rows}
        for t in self.active_tickers:
            reg[t] = {
                "id": t, "source": "yahoo", "symbol": t, "label": names[t],
                "kind": "price", "region": stock_region, "lag": lags[stock_region], "group": "stock",
                "beta_shift": 0,
            }
        for m in self.market:
            region = m.get("region", "us")
            reg[m["id"]] = {
                "id": m["id"], "source": "yahoo", "symbol": m["symbol"], "label": m.get("label", m["id"]),
                "kind": m.get("kind", "price"), "region": region, "lag": int(m.get("lag", lags[region])),
                "group": "market", "beta_shift": shifts[region],
            }
        for e in self.etfs:
            if e["ticker"] in reg:  # already collected as a market series (e.g. XLK, TLT)
                continue
            reg[e["ticker"]] = {
                "id": e["ticker"], "source": "yahoo", "symbol": e["ticker"], "label": e.get("name", e["ticker"]),
                "kind": "price", "region": "us", "lag": lags["us"], "group": "etf", "beta_shift": 0,
            }
        for f in self.cfg.get("fred", []):
            reg[f["id"]] = {
                "id": f["id"], "source": "fred", "symbol": f["series"], "label": f.get("label", f["id"]),
                "kind": f.get("kind", "rate"), "region": "us", "lag": int(f.get("lag", 3)), "group": "macro",
                "beta_shift": shifts["fred"],
            }
        for e in self.cfg.get("ecos", []):
            reg[e["id"]] = {
                "id": e["id"], "source": "ecos", "symbol": f"{e['stat']}/{e['cycle']}/{e['item']}",
                "stat": e["stat"], "cycle": e["cycle"], "item": e["item"], "label": e.get("label", e["id"]),
                "kind": e.get("kind", "rate"), "region": "kr", "lag": int(e.get("lag", 1)), "group": "macro",
                "beta_shift": shifts["ecos"],
            }
        return reg

    def stock_name(self, ticker: str) -> str:
        for s in self.universe_rows + self.etfs:
            if s["ticker"] == ticker:
                return s.get("name") or ticker
        return ticker


def universe_rows(cfg: dict, home: Path) -> list[dict]:
    uni = cfg.get("universe", {})
    if uni.get("stocks_file"):
        path = home / uni["stocks_file"]
        bundled = _bundled_config()
        if not path.exists() and bundled is not None and (bundled.parent / uni["stocks_file"]).exists():
            path.parent.mkdir(parents=True, exist_ok=True)  # first run of the exe: seed the S&P 500 file
            shutil.copyfile(bundled.parent / uni["stocks_file"], path)
        if path.exists():
            return universe_file.read_file(path) + extra_rows(cfg, home)
    return [{**s, "added": str(s.get("added", "")), "removed": str(s.get("removed", ""))}
            for s in uni.get("stocks", [])] + extra_rows(cfg, home)


def extra_rows(cfg: dict, home: Path) -> list[dict]:
    """User-added US stocks outside the index (``[universe].extra_file``), tagged ``extra``."""
    f = cfg.get("universe", {}).get("extra_file")
    if not f or not (home / f).exists():
        return []
    return [{**r, "extra": True} for r in universe_file.read_file(home / f)]


def load_dotenv(path: Path) -> None:
    """KEY=VALUE lines from home/.env, without overriding variables that are already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def load(home: Path | str | None = None) -> Settings:
    home = Path(home).resolve() if home else find_home()
    load_dotenv(home / ".env")
    path = home / "config.toml"
    with path.open("rb") as fh:
        cfg = tomllib.load(fh)
    validate(cfg, [s["ticker"] for s in universe_rows(cfg, home)])
    Store.dividend_tax = float(cfg.get("universe", {}).get("dividend_tax", 0.15))
    paths = Paths.from_home(home, cfg).ensure()
    apply_champion(cfg, paths)
    return Settings(cfg=cfg, paths=paths)


def deep_merge(base: dict, extra: dict) -> dict:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def apply_champion(cfg: dict, paths: Paths) -> None:
    """The research loop's current champion (outputs/research/champion.json) overrides the model, dataset
    and strategy settings of config.toml. Set STOCKAI_NO_CHAMPION=1 to use config.toml as written."""
    path = paths.outputs / "research" / "champion.json"
    if os.environ.get("STOCKAI_NO_CHAMPION") or not path.exists():
        return
    champ = json.loads(path.read_text(encoding="utf-8"))
    cfg["_base"] = {k: copy.deepcopy(cfg.get(k, {})) for k in ("model", "dataset", "strategy")}
    deep_merge(cfg, champ.get("overrides", {}))
    cfg["_champion_id"] = champ.get("id")
    cfg["_champion_kind"] = champ.get("kind")
    if champ.get("rule"):
        cfg["_champion_rule"] = champ["rule"]
    proxy = str(cfg.get("universe", {}).get("equal_weight_etf", "") or "")
    if champ.get("kind") == "equal_weight" and proxy:
        # An equal-weight book over ~500 stocks is held as one equal-weight index ETF (RSP): same exposure,
        # one order instead of hundreds of $2 fractions, and buyable in whole shares through the broker.
        cfg["_champion_rule"] = {"rule": "hold", "universe": [proxy]}
        cfg.setdefault("strategy", {}).update({"max_positions": 1, "entry_threshold": -1e9, "exit_threshold": -1e9,
                                               "max_hold_days": 1_000_000_000, "rank_exit": 0,
                                               "rebalance_band": 0.5, "fractional": True})


def validate(cfg: dict, stock_tickers: list[str] | None = None) -> None:
    ids: set[str] = set()
    for s in cfg.get("universe", {}).get("stocks", []):
        if "ticker" not in s:
            raise ValueError("every [universe].stocks entry needs a ticker")
    ids |= set(stock_tickers if stock_tickers is not None else [s["ticker"] for s in
                                                                  cfg.get("universe", {}).get("stocks", [])])
    for section in ("market", "fred", "ecos"):
        for entry in cfg.get(section, []):
            if entry["id"] in ids:
                raise ValueError(f"duplicate series id: {entry['id']}")
            ids.add(entry["id"])
            if section == "market" and entry.get("region", "us") not in REGION_LAG:
                raise ValueError(f"{entry['id']}: unknown region {entry.get('region')}")
    market_symbols = {m["id"]: m["symbol"] for m in cfg.get("market", [])}
    stock_ids = set(stock_tickers if stock_tickers is not None else [s["ticker"] for s in
                                                                     cfg.get("universe", {}).get("stocks", [])])
    for e in cfg.get("universe", {}).get("etfs", []):
        if e["ticker"] in stock_ids or market_symbols.get(e["ticker"], e["ticker"]) != e["ticker"]:
            raise ValueError(f"ETF {e['ticker']} clashes with another series id")
    bench = cfg.get("universe", {}).get("benchmark", "SPX")
    if bench not in ids:
        raise ValueError(f"[universe].benchmark {bench} is not a configured series id")
    for f in cfg.get("factors", []):
        if f["series"] not in ids:
            raise ValueError(f"factor {f['id']} uses unknown series {f['series']}")
    for c in cfg.get("composites", []):
        for comp in c["components"]:
            if comp["series"] not in ids:
                raise ValueError(f"composite {c['id']} uses unknown series {comp['series']}")
    adj = cfg.get("adjust", {})
    lo, hi = adj.get("multiplier_bounds", [0.7, 1.3])
    if not (0 < lo <= 1 <= hi <= 2):
        raise ValueError("adjust.multiplier_bounds must contain 1.0 and stay within (0, 2]")
