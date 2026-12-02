"""Kraken public 15-minute candles (api.kraken.com, no API keys).

Kraken's public OHLC endpoint only returns the most recent 720 candles (about 7.5 days at 15 minutes),
so Kraken history is built up going forward: each run appends new candles to the stored file.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from regime_lab.config import CANDLE_COLUMNS, INTERVAL_MINUTES, KRAKEN_PAIRS

URL = "https://api.kraken.com/0/public/OHLC"


def fetch_recent(coin: str, session: requests.Session | None = None) -> pd.DataFrame:
    """Latest closed 15m candles for coin/USD on Kraken. The still-open last candle is dropped."""
    session = session or requests.Session()
    r = session.get(URL, params={"pair": KRAKEN_PAIRS[coin], "interval": INTERVAL_MINUTES}, timeout=30)
    r.raise_for_status()
    body = r.json()
    if body.get("error"):
        raise RuntimeError(f"Kraken error for {coin}: {body['error']}")
    key = next(k for k in body["result"] if k != "last")
    rows = body["result"][key][:-1]  # last row is the candle still forming
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "vwap", "volume", "count"])
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(df["time"].astype("int64"), unit="s", utc=True),
        "open": df["open"].astype(float),
        "high": df["high"].astype(float),
        "low": df["low"].astype(float),
        "close": df["close"].astype(float),
        "volume": df["volume"].astype(float),
        "quote_volume": df["vwap"].astype(float) * df["volume"].astype(float),
        "trades": df["count"].astype("int64"),
    })
    time.sleep(1.0)  # stay well inside Kraken's public rate limit
    return out[CANDLE_COLUMNS]


def merge(existing: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Append new candles; on overlap the newer download wins."""
    if existing is None or existing.empty:
        return new.sort_values("timestamp").reset_index(drop=True)
    df = pd.concat([existing, new], ignore_index=True)
    return df.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)
