"""50-day trend rule on a basket of coins. Each coin gets an equal slot (1/N of capital); a slot holds
its coin only while that coin's daily close is above its own 50-day average, otherwise cash.
Signal at the daily close, applied from the next day. Costs 0.15% per switch. SIMULATED RESULTS.

    python scripts/trend_basket.py              # fixed basket: today's top 5 (BTC ETH BNB XRP SOL)
    python scripts/trend_basket.py --pit        # point-in-time: each month's top 5 by 30-day volume (incl. dead coins)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd

from regime_lab import config as C

COST = C.FEE_RATE + C.SLIPPAGE_RATE
FIXED = ["BTC", "ETH", "BNB", "XRP", "SOL"]
STABLES = {"USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "PAXG", "EUR", "WBTC"}


def fixed_panel():
    px = {}
    for c in FIXED:
        d = pd.read_parquet(C.DATA_DIR / "binance" / f"{c}USDT_15m.parquet").set_index("timestamp").close
        px[c] = d.resample("1D").last()
    return pd.DataFrame(px), None


def pit_panel():
    sys.path.insert(0, str(C.ROOT / "scripts"))
    from momentum import broad_panel
    px, vol = broad_panel()
    px = px[[c for c in px if c.split("#")[0] not in STABLES]]
    vol = vol[px.columns]
    # membership fixed for each calendar month from the volume ranking on its first day
    first = vol.groupby([vol.index.year, vol.index.month]).transform("first")
    member = first.rank(axis=1, ascending=False) <= 5
    return px, member


def run(px: pd.DataFrame, member: pd.DataFrame | None, use_filter: bool = True) -> pd.Series:
    ret = px.pct_change(fill_method=None)
    above = px > px.rolling(50).mean()
    slot = 1 / 5
    inb = member if member is not None else px.notna()
    on = (above if use_filter else px.notna()) & inb & px.notna()
    w = on.astype(float) * slot
    held = w.shift(1).fillna(0)
    turnover = (w - w.shift(1).fillna(0)).abs().sum(axis=1).shift(1).fillna(0)
    return (held * ret.fillna(0)).sum(axis=1) - turnover * COST


def report(name, r):
    eq = (1 + r).cumprod()
    yrs = len(r) / 365
    print(f"{name:42s} CAGR {100 * (eq.iloc[-1] ** (1 / yrs) - 1):6.1f}%  max DD {100 * (eq / eq.cummax() - 1).min():6.1f}%  "
          f"Sharpe {r.mean() / r.std() * np.sqrt(365):.2f}  end ${250 * eq.iloc[-1]:,.0f} from $250")
    print(" " * 4, {y: round(100 * ((1 + x).prod() - 1), 1) for y, x in r.groupby(r.index.year)})


if __name__ == "__main__":
    pit = "--pit" in sys.argv
    px, member = pit_panel() if pit else fixed_panel()
    start = "2020-03-01"   # after 50 days of history
    sel = lambda s: s[s.index >= start]
    label = "point-in-time top 5" if pit else "fixed top 5"
    print(f"Window {start} to {px.index[-1].date()}")
    report(f"50-day rule, {label}", sel(run(px, member, True)))
    report(f"buy & hold, {label} (rebalanced daily)", sel(run(px, member, False)))
    btc = px["BTC"]
    rb = btc.pct_change()
    report("buy & hold BTC", sel(rb.fillna(0)))
    w = (btc > btc.rolling(50).mean()).astype(float).shift(1).fillna(0)
    report("50-day rule, BTC only", sel((w * rb - w.diff().abs().fillna(0) * COST).fillna(0)))
    if not pit:
        two = px[["BTC", "ETH"]]
        on = (two > two.rolling(50).mean()).astype(float) * 0.5
        held = on.shift(1).fillna(0)
        turn = (on - on.shift(1).fillna(0)).abs().sum(axis=1).shift(1).fillna(0)
        report("50-day rule, BTC + ETH half each", sel((held * two.pct_change().fillna(0)).sum(axis=1) - turn * COST))
    if pit:
        m = member[member.index >= start]
        print("\nMembers by year:", {y: sorted({c for c in g.columns[g.any()]}) for y, g in m.groupby(m.index.year)})
