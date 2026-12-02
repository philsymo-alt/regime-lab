"""Causal features: every value at bar t uses only bars up to and including t."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: candles with timestamp, open, high, low, close, volume (15m, sorted)."""
    df = df.reset_index(drop=True)
    c = df["close"].astype(float)
    lr = np.log(c).diff()
    vol_16 = lr.rolling(16).std()
    vol_96 = lr.rolling(96).std()
    vol_192 = lr.rolling(192).std()
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema96 = c.ewm(span=96, adjust=False).mean()
    prev_close = c.shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_close).abs(),
                    (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    out = pd.DataFrame({
        "timestamp": df["timestamp"].reset_index(drop=True),
        "open": df["open"].values, "high": df["high"].values,
        "low": df["low"].values, "close": c.values,
        # HMM inputs
        "trend_32": (np.log(c / c.shift(32)) / (vol_96 * np.sqrt(32))).values,  # 8h move in vol units
        "ma_dist": (np.log(c / ema96) / vol_96).values,                          # distance from 24h EMA
        "log_vol_16": np.log(vol_16).values,                                     # 4h volatility level
        "vol_ratio": np.log(vol_16 / vol_192).values,                            # <0 = compressed (squeeze)
        # strategy helpers
        "ema20": ema20.values, "ema96": ema96.values,
        "atr14": tr.rolling(14).mean().values,
        "sma48": c.rolling(48).mean().values,
        "std48": c.rolling(48).std().values,
        "hh48": df["high"].rolling(48).max().shift(1).values,   # prior 12h high, excluding this bar
        "ll48": df["low"].rolling(48).min().shift(1).values,
    })
    return out.replace([np.inf, -np.inf], np.nan)


class Scaler:
    """Per-asset standardisation fitted on the training window only."""

    def __init__(self, cols):
        self.cols = list(cols)
        self.mean = None
        self.std = None

    def fit(self, f: pd.DataFrame) -> "Scaler":
        x = f[self.cols]
        self.mean = x.mean()
        self.std = x.std().replace(0, 1.0)
        return self

    def transform(self, f: pd.DataFrame) -> np.ndarray:
        return ((f[self.cols] - self.mean) / self.std).to_numpy()


def resample(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Aggregate 15m candles into bigger bars (left-labelled, UTC-aligned). Incomplete bars are dropped."""
    if minutes == 15:
        return df.reset_index(drop=True)
    g = df.set_index("timestamp").resample(f"{minutes}min", label="left", closed="left")
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": g["volume"].sum(),
                        "quote_volume": g["quote_volume"].sum(), "trades": g["trades"].sum(),
                        "n": g["close"].count()})
    out = out[out.n == minutes // 15].drop(columns="n")
    return out.reset_index()
