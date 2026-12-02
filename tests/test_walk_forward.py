import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("wf", Path(__file__).resolve().parent.parent / "scripts" / "walk_forward.py")
wf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wf)


def raw(n=48, start="2025-01-01", drop=()):
    idx = pd.date_range(start, periods=n, freq="60min", tz="UTC")
    d = pd.DataFrame({"open": 1.0, "high": 1.1, "low": 0.9, "close": np.arange(1, n + 1, dtype=float),
                      "volume": 1.0, "quote_volume": 1.0, "trades": 1}, index=idx)
    return d.drop(index=d.index[list(drop)])


def test_fold_frame_fills_short_gap_flat():
    r = raw(drop=[5, 6])
    idx = pd.date_range("2025-01-01", periods=48, freq="60min", tz="UTC")
    d = wf.fold_frame(r, idx, 60)
    assert len(d) == 48 and d.close.iloc[5] == d.close.iloc[4] == 5.0
    assert d.high.iloc[5] == d.low.iloc[5] == 5.0 and d.volume.iloc[5] == 0


def test_fold_frame_rejects_late_listing_and_long_gap():
    idx = pd.date_range("2025-01-01", periods=48, freq="60min", tz="UTC")
    assert wf.fold_frame(raw(start="2025-01-02"), idx, 60) is None
    assert wf.fold_frame(raw(drop=range(5, 31)), idx, 60) is None


def test_risk_filter_is_flat_in_downtrend():
    n = 10
    f = pd.DataFrame({"close": np.linspace(100, 90, n)})
    post = pd.DataFrame({"TREND_UP": 0.0, "TREND_DOWN": 1.0, "CHOP": 0.0, "SQUEEZE": 0.0}, index=range(n))
    out = wf.risk_filter({"A": {"f": f, "post": post}}, np.ones(n, bool), fee=0.001)
    assert out["filter_return_pct"] == 0 and out["time_invested_pct"] == 0
    assert out["hold_return_pct"] < 0
