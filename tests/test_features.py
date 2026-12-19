from datetime import UTC

import numpy as np
import pandas as pd

from stockai.collect import first_incomplete_date
from stockai.features import align_asof, build_dataset, series_transforms, stock_targets
from stockai.store import Store


def test_align_asof_respects_availability_lag():
    idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])
    frame = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]}, index=idx)
    decision = pd.DatetimeIndex(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05"]))
    out = align_asof(decision, frame, lag_days=1)
    # value dated d is usable from d+1 only
    assert out.loc["2024-01-02", "v"] == 1.0
    assert out.loc["2024-01-03", "v"] == 2.0
    assert out.loc["2024-01-05", "v"] == 4.0
    out2 = align_asof(decision, frame, lag_days=3)
    assert np.isnan(out2.loc["2024-01-02", "v"])
    assert out2.loc["2024-01-05", "v"] == 2.0


def test_transforms_are_trailing_only():
    s = pd.Series(np.exp(np.linspace(0, 1, 400)), index=pd.bdate_range("2020-01-01", periods=400))
    full = series_transforms(s, "price")
    part = series_transforms(s.iloc[:300], "price")
    pd.testing.assert_frame_equal(full.iloc[:300], part, check_freq=False)


def test_target_is_open_to_future_close():
    idx = pd.bdate_range("2024-01-01", periods=6)
    df = pd.DataFrame({"open": [10, 11, 12, 13, 14, 15.0], "high": 20.0, "low": 5.0,
                       "close": [10.5, 11.5, 12.5, 13.5, 14.5, 15.5], "adj_close": [10.5, 11.5, 12.5, 13.5, 14.5, 15.5],
                       "volume": 1.0}, index=idx)
    t = stock_targets(df, [1, 3])
    assert abs(t["y1"].iloc[0] - np.log(10.5 / 10)) < 1e-12
    assert abs(t["y3"].iloc[0] - np.log(12.5 / 10)) < 1e-12
    assert np.isnan(t["y3"].iloc[-1])


def test_dataset_has_no_future_information(settings):
    ds = build_dataset(settings)
    f = ds.frame
    assert len(f) > 1000 and len(ds.feature_cols) > 50
    # own__r1 at decision date t must equal the previous session's close-to-close return
    from stockai.store import Store

    raw = Store(settings.paths.db).read_ohlcv("AAA")
    row = f[f["ticker"] == "AAA"].iloc[-50]
    prev = raw.index[raw.index < row["date"]]
    expected = np.log(raw["adj_close"][prev[-1]] / raw["adj_close"][prev[-2]])
    assert abs(row["own__r1"] - expected) < 1e-5


def test_prediction_row_for_future_date(settings):
    from datetime import date

    ds = build_dataset(settings, decision_date=date(2025, 1, 2))
    rows = ds.frame[ds.frame["date"] == pd.Timestamp("2025-01-02")]
    assert len(rows) == 4
    assert rows["y5"].isna().all()
    assert rows["own__r1"].notna().all()


def test_incomplete_bars_are_detected():
    from datetime import datetime

    now = datetime(2026, 12, 17, 1, 50, tzinfo=UTC)  # 10:50 KST, KRX open
    assert str(first_incomplete_date("kr", now)) == "2026-12-17"
    assert str(first_incomplete_date("us", now)) == "2026-12-17"  # 12-16 US session closed at 06:00 KST
    late = datetime(2026, 12, 17, 7, 30, tzinfo=UTC)  # 16:30 KST
    assert str(first_incomplete_date("kr", late)) == "2026-12-18"


def test_us_decision_date_follows_new_york_open():
    from datetime import datetime

    from stockai.signals import next_decision_date

    # 2026-12-17 21:30 KST = 07:30 ET Thursday → before the open: decide for Thursday's session
    assert str(next_decision_date(datetime(2026, 12, 17, 12, 30, tzinfo=UTC))) == "2026-12-17"
    # 2026-12-18 00:30 KST = 10:30 ET Thursday → market already open: next session is Friday
    assert str(next_decision_date(datetime(2026, 12, 17, 15, 30, tzinfo=UTC))) == "2026-12-18"
    # Friday after the open → Monday
    assert str(next_decision_date(datetime(2026, 12, 18, 16, 0, tzinfo=UTC))) == "2026-12-21"


def test_asian_close_is_usable_same_day_for_us_decision(settings):
    reg = settings.registry()
    assert reg["KOSPI"]["lag"] == 0 and reg["NIKKEI"]["lag"] == 0
    assert reg["SPX"]["lag"] == 1 and reg["DAX"]["lag"] == 1 and reg["USDKRW"]["lag"] == 1
    assert reg["AAA"]["region"] == "us" and reg["AAA"]["lag"] == 1
    assert not any(c.startswith("KOSPI__") for c in build_dataset(settings).feature_cols)  # macro = "core"
    settings.cfg["dataset"]["macro"] = "all"
    ds = build_dataset(settings)
    store = Store(settings.paths.db)
    k = store.read_ohlcv("KOSPI")["close"]
    row = ds.frame[ds.frame["ticker"] == "AAA"].iloc[-30]
    t = row["date"]
    expected = np.log(k.loc[:t]).diff().iloc[-1]  # KOSPI return of the same date t
    assert abs(row["KOSPI__r1"] - expected) < 1e-5
