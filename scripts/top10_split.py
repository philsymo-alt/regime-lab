"""$10k split: BTC 35%, ETH 25%, rest spread over the other coins of each month's top 10 by
30-day volume (point-in-time, incl. coins that later died). Each slot follows its coin's own
50-day rule (in above the 50-day average, else cash). Members re-assessed on the 1st of each month.
Costs 0.15% per switch. SIMULATED RESULTS.

    python scripts/top10_split.py            # 8 alts x 5%
    python scripts/top10_split.py --alts=5   # 5 alts x 8%
    python scripts/top10_split.py --mom=90   # alts = strongest 90-day gainers among the top 30 by volume
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from regime_lab import config as C
from momentum import broad_panel
from trend_basket import STABLES

COST = C.FEE_RATE + C.SLIPPAGE_RATE
CORE = {"BTC": 0.35, "ETH": 0.25}


def weights(px, vol, n_alts, use_filter, mom=0, pool=30):
    alts = [c for c in px if c.split("#")[0] not in STABLES | set(CORE)]
    month = [vol.index.year, vol.index.month]
    first = vol[alts].groupby(month).transform("first")
    if mom:
        liquid = first.rank(axis=1, ascending=False) <= pool
        gain = (px[alts] / px[alts].shift(mom) - 1).groupby(month).transform("first").where(liquid)
        member = gain.rank(axis=1, ascending=False) <= n_alts
    else:
        member = first.rank(axis=1, ascending=False) <= n_alts
    w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    w[alts] = member.astype(float) * ((1 - sum(CORE.values())) / n_alts)
    for c, x in CORE.items():
        w[c] = x
    w = w.where(px.notna(), 0.0)
    if use_filter:
        w = w.where(px > px.rolling(50).mean(), 0.0)
    return w, member


def daily_returns(px, w):
    ret = px.pct_change(fill_method=None).fillna(0)
    held = w.shift(1).fillna(0)
    turn = (w - w.shift(1).fillna(0)).abs().sum(axis=1).shift(1).fillna(0)
    return (held * ret).sum(axis=1) - turn * COST


def rolling_1y(r, start_cash, starts):
    lr = np.log1p(r)
    c = lr.cumsum()
    out = {}
    for d in starts:
        e = d + pd.Timedelta(days=365)
        if e > r.index[-1]:
            break
        out[d] = start_cash * np.exp(c.loc[e] - c.loc[d])
    return pd.Series(out)


if __name__ == "__main__":
    n = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--alts=")), 8))
    mom = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--mom=")), 0))
    px, vol = broad_panel()
    px = px[px.index >= "2019-06-01"]; vol = vol.loc[px.index]
    w, member = weights(px, vol, n, True, mom)
    wh, _ = weights(px, vol, n, False, mom)
    rr, rh = daily_returns(px, w), daily_returns(px, wh)
    print(f"Data to {px.index[-1].date()}; {n} alts x {100 * 0.4 / n:.0f}%; " + (f"picked by {mom}-day gain in top 30" if mom else "picked by volume"))
    for name, r in [("rule", rr), ("hold", rh)]:
        s = r[r.index >= "2023-01-01"]; eq = 10000 * (1 + s).cumprod()
        print(f"{name}: 2023-> end ${eq.iloc[-1]:,.0f}  maxDD {100 * (eq / eq.cummax() - 1).min():.0f}%  "
              f"by year {{{', '.join(f'{y}: {100 * ((1 + x).prod() - 1):+.0f}%' for y, x in s.groupby(s.index.year))}}}")
    starts = rr.index[(rr.index >= "2020-12-01")]
    R, H = rolling_1y(rr, 10000, starts), rolling_1y(rh, 10000, starts)
    q = lambda s: [f"${s.quantile(p):,.0f}" for p in (.1, .25, .5, .75, .9)] + [f"{100 * (s < 10000).mean():.0f}%", f"${s.min():,.0f}", f"${s.max():,.0f}"]
    print("1y from $10k  p10 p25 median p75 p90 | chance down | worst | best", len(R), "starts")
    print(" rule", q(R)); print(" hold", q(H))
    allcash = w.sum(axis=1).reindex(R.index) == 0
    print(f" all-cash starts {allcash.sum()}: rule median ${R[allcash].median():,.0f} down {100*(R[allcash]<1e4).mean():.0f}% | hold median ${H[allcash].median():,.0f} down {100*(H[allcash]<1e4).mean():.0f}%")
    print(" median by start year rule/hold:", {y: (f"${R[R.index.year == y].median():,.0f}", f"${H[H.index.year == y].median():,.0f}") for y in sorted(set(R.index.year))})
    last = member.iloc[-1]; inn = w.iloc[-1]
    print("Latest month members:", [c for c in last.index if last[c]], "| in now:", [c for c in inn.index if inn[c] > 0])
    print("Members per year (distinct alts):", {y: sorted({c for c in member.columns if member[member.index.year == y][c].any()}) for y in (2021, 2023, 2025)})
