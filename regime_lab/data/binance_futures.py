"""Binance USD-M perpetual futures history from the public archive (no keys): funding rates and 1h klines."""
from __future__ import annotations

import io
import zipfile
from datetime import date

import pandas as pd
import requests

from regime_lab.data.binance_history import _fetch_zip, months_between

BASE = "https://data.binance.vision/data/futures/um/monthly"


def _csv(blob: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        with z.open(z.namelist()[0]) as f:
            return pd.read_csv(f, header=None)


def funding(coin: str, start: date, end: date, s: requests.Session) -> pd.DataFrame:
    """Funding events: timestamp (UTC), rate (fraction per interval, e.g. 0.0001 = 0.01%)."""
    sym, frames = f"{coin}USDT", []
    for y, m in months_between(start, end):
        blob = _fetch_zip(f"{BASE}/fundingRate/{sym}/{sym}-fundingRate-{y}-{m:02d}.zip", s)
        if blob is None:
            continue
        df = _csv(blob)
        if not str(df.iloc[0, 0]).isdigit():
            df = df.iloc[1:]
        t = pd.to_numeric(df.iloc[:, 0])
        frames.append(pd.DataFrame({"timestamp": pd.to_datetime(t, unit="ms", utc=True).dt.floor("h"),
                                    "rate": pd.to_numeric(df.iloc[:, -1])}))
    if not frames:
        return pd.DataFrame(columns=["timestamp", "rate"])
    return pd.concat(frames).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def klines_1h(coin: str, start: date, end: date, s: requests.Session) -> pd.DataFrame:
    sym, frames = f"{coin}USDT", []
    for y, m in months_between(start, end):
        blob = _fetch_zip(f"{BASE}/klines/{sym}/1h/{sym}-1h-{y}-{m:02d}.zip", s)
        if blob is None:
            continue
        df = _csv(blob)
        if not str(df.iloc[0, 0]).isdigit():
            df = df.iloc[1:]
        t = pd.to_numeric(df.iloc[:, 0])
        frames.append(pd.DataFrame({"timestamp": pd.to_datetime(t, unit="ms", utc=True),
                                    "open": pd.to_numeric(df.iloc[:, 1]), "close": pd.to_numeric(df.iloc[:, 4])}))
    if not frames:
        return pd.DataFrame(columns=["timestamp", "open", "close"])
    return pd.concat(frames).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
