"""Reference: hold BTC only while its daily close is above its 50-day average (else cash).
Costs 0.15% per switch. Jan 2020 - Nov 2026.   python scripts/btc_trend.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd

from regime_lab import config as C

d = pd.read_parquet(C.DATA_DIR / "binance" / "BTCUSDT_15m.parquet").set_index("timestamp").close.resample("1D").last()
r = d.pct_change()
on = (d > d.rolling(50).mean()).astype(float)
w = on.shift(1).fillna(0)
rr = (w * r - w.diff().abs().fillna(0) * (C.FEE_RATE + C.SLIPPAGE_RATE))[d.index >= "2020-01-01"].fillna(0)
for name, x in (("BTC above 50-day average", rr), ("BTC buy & hold", r[d.index >= "2020-01-01"].fillna(0))):
    eq = (1 + x).cumprod()
    yrs = len(x) / 365
    print(f"{name}: CAGR {100 * (eq.iloc[-1] ** (1 / yrs) - 1):.1f}%, max drawdown {100 * (eq / eq.cummax() - 1).min():.1f}%, "
          f"Sharpe {x.mean() / x.std() * np.sqrt(365):.2f}")
    print("   by year:", x.groupby(x.index.year).apply(lambda y: round(100 * ((1 + y).prod() - 1), 1)).to_dict())
