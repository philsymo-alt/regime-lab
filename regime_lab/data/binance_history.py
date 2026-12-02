"""Download Binance spot 15-minute candles from Binance's public data archive (data.binance.vision).

No API keys. Monthly zip files for whole months, daily zip files for the current month.
Each file is checked against Binance's published SHA-256 checksum.
"""
from __future__ import annotations

import hashlib
import io
import zipfile
from datetime import date, timedelta

import pandas as pd
import requests

from regime_lab.config import BINANCE_QUOTE, CANDLE_COLUMNS, INTERVAL

BASE = "https://data.binance.vision/data/spot"
RAW_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]


def _fetch_zip(url: str, session: requests.Session) -> bytes | None:
    r = session.get(url, timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    blob = r.content
    c = session.get(url + ".CHECKSUM", timeout=30)
    if c.status_code == 200:
        expected = c.text.split()[0].strip().lower()
        actual = hashlib.sha256(blob).hexdigest()
        if expected != actual:
            raise ValueError(f"checksum mismatch for {url}")
    return blob


def _parse(blob: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        name = z.namelist()[0]
        with z.open(name) as f:
            df = pd.read_csv(f, header=None)
    # Some files carry a header row; drop it if present.
    if isinstance(df.iloc[0, 0], str) and not str(df.iloc[0, 0]).isdigit():
        df = df.iloc[1:]
    df.columns = RAW_COLUMNS[: df.shape[1]]
    t = pd.to_numeric(df["open_time"])
    # Binance switched spot files from milliseconds to microseconds in January 2025.
    unit = "us" if t.iloc[0] > 10**14 else "ms"
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(t, unit=unit, utc=True),
        "open": pd.to_numeric(df["open"]),
        "high": pd.to_numeric(df["high"]),
        "low": pd.to_numeric(df["low"]),
        "close": pd.to_numeric(df["close"]),
        "volume": pd.to_numeric(df["volume"]),
        "quote_volume": pd.to_numeric(df["quote_volume"]),
        "trades": pd.to_numeric(df["trades"]).astype("int64"),
    })
    return out[CANDLE_COLUMNS]


def months_between(start: date, end: date) -> list[tuple[int, int]]:
    """Whole months from start's month up to (not including) end's month."""
    out, y, m = [], start.year, start.month
    while (y, m) < (end.year, end.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def download_symbol(coin: str, start: date, end: date, session: requests.Session | None = None) -> pd.DataFrame:
    """All 15m candles for coin/USDT from start up to end (exclusive, UTC days)."""
    session = session or requests.Session()
    sym = f"{coin}{BINANCE_QUOTE}"
    frames = []
    def daily(first: date, stop: date) -> None:
        d = first
        while d < stop:
            url = f"{BASE}/daily/klines/{sym}/{INTERVAL}/{sym}-{INTERVAL}-{d:%Y-%m-%d}.zip"
            blob = _fetch_zip(url, session)
            if blob is not None:
                frames.append(_parse(blob))
            d += timedelta(days=1)

    for y, m in months_between(start, end):
        url = f"{BASE}/monthly/klines/{sym}/{INTERVAL}/{sym}-{INTERVAL}-{y}-{m:02d}.zip"
        blob = _fetch_zip(url, session)
        if blob is not None:
            frames.append(_parse(blob))
        else:
            # Binance publishes last month's file a few days into the new month; use daily files until then.
            nxt = date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)
            if nxt >= end - timedelta(days=40):
                daily(date(y, m, 1), nxt)
    daily(date(end.year, end.month, 1), end)
    if not frames:
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df = df[df["timestamp"] >= pd.Timestamp(start, tz="UTC")]
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
