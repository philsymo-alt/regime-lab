"""Data quality checks for candle tables. Returns findings; never silently fixes data."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from regime_lab.config import CANDLE_COLUMNS, INTERVAL_MINUTES


@dataclass
class QualityReport:
    rows: int
    first: pd.Timestamp | None
    last: pd.Timestamp | None
    missing_bars: int
    gaps: list[tuple[pd.Timestamp, pd.Timestamp, int]] = field(default_factory=list)  # (after, before, bars missing)
    duplicates: int = 0
    out_of_order: int = 0
    bad_ohlc: int = 0
    non_positive_price: int = 0
    negative_volume: int = 0
    zero_volume_bars: int = 0

    @property
    def ok(self) -> bool:
        return (self.duplicates == 0 and self.out_of_order == 0 and self.bad_ohlc == 0
                and self.non_positive_price == 0 and self.negative_volume == 0)


def check(df: pd.DataFrame, interval_minutes: int = INTERVAL_MINUTES) -> QualityReport:
    missing_cols = set(CANDLE_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"missing columns: {sorted(missing_cols)}")
    if df.empty:
        return QualityReport(0, None, None, 0)
    ts = df["timestamp"]
    step = pd.Timedelta(minutes=interval_minutes)
    diffs = ts.diff().iloc[1:]
    out_of_order = int((diffs <= pd.Timedelta(0)).sum())
    duplicates = int(ts.duplicated().sum())
    gaps = []
    missing = 0
    for i in diffs.index[diffs > step]:
        n = int(diffs[i] / step) - 1
        missing += n
        gaps.append((ts[i - 1] if (i - 1) in ts.index else ts.iloc[0], ts[i], n))
    hi_ok = df["high"] >= df[["open", "close", "low"]].max(axis=1)
    lo_ok = df["low"] <= df[["open", "close", "high"]].min(axis=1)
    prices = df[["open", "high", "low", "close"]]
    return QualityReport(
        rows=len(df),
        first=ts.iloc[0],
        last=ts.iloc[-1],
        missing_bars=missing,
        gaps=gaps,
        duplicates=duplicates,
        out_of_order=out_of_order,
        bad_ohlc=int((~(hi_ok & lo_ok)).sum()),
        non_positive_price=int((prices <= 0).any(axis=1).sum()),
        negative_volume=int((df["volume"] < 0).sum()),
        zero_volume_bars=int((df["volume"] == 0).sum()),
    )
