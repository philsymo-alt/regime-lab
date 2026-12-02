"""Funding-rate carry, Jan 2020 - Nov 2026, rules fixed in advance. SIMULATED RESULTS - PAPER TRADING.

Position per coin: buy spot and short the same notional of its USDT perpetual (price moves cancel).
It earns the funding that perp longs pay shorts (and pays it when funding is negative), plus or minus
the small change in the spot-perp price gap. Capital per coin = 2x notional (spot + 1x perp margin).

Every 8h (00/08/16 UTC): signal = average funding over the last 7 days (21 periods).
Hold the TOP_K coins whose signal is above ENTER (annualised), exit a coin when its signal drops below EXIT.
Costs on every entry and exit: spot 0.10% + perp 0.05% fees + 0.05% slippage on each leg.
    python scripts/carry.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd

from regime_lab import config as C

OUT = C.ROOT / "runs" / "carry"
PER_YEAR = 3 * 365
LEG_COST = C.FEE_RATE + C.PERP_FEE_RATE + 2 * C.SLIPPAGE_RATE    # per unit notional, entry or exit


def panel():
    grid = pd.date_range("2020-01-01", "2026-12-01", freq="8h", tz="UTC")
    spot, perp, fund = {}, {}, {}
    for c in C.UNIVERSE:
        s = pd.read_parquet(C.DATA_DIR / "binance" / f"{c}USDT_15m.parquet").set_index("timestamp").close
        spot[c] = s.reindex(grid - pd.Timedelta("15min")).set_axis(grid)        # close of bar ending at t
        p = pd.read_parquet(C.DATA_DIR / "futures" / f"{c}_perp_1h.parquet").set_index("timestamp").close
        perp[c] = p.reindex(grid - pd.Timedelta("1h")).set_axis(grid)
        f = pd.read_parquet(C.DATA_DIR / "futures" / f"{c}_funding.parquet").set_index("timestamp").rate
        # sum all funding events in (t-8h, t], so 4h-interval periods are counted fully
        fund[c] = f.groupby(f.index.ceil("8h")).sum().reindex(grid)
    return pd.DataFrame(spot), pd.DataFrame(perp), pd.DataFrame(fund)


def run(spot, perp, fund, top_k=3, enter_ann=0.10, exit_ann=0.0):
    enter, exit_ = enter_ann / PER_YEAR, exit_ann / PER_YEAR
    sig = fund.rolling(21, min_periods=21).mean()
    hedge = (spot.pct_change(fill_method=None) - perp.pct_change(fill_method=None))   # long spot, short perp
    held = set()
    rets, n_held, costs = [], [], []
    idx = spot.index
    for i in range(1, len(idx)):
        t_prev, t = idx[i - 1], idx[i]
        # P&L from t_prev to t on positions chosen at t_prev
        if held:
            vals = [hedge.at[t, c] + (fund.at[t, c] if np.isfinite(fund.at[t, c]) else 0.0) for c in held]
            pnl = float(np.nanmean(vals)) if np.isfinite(vals).any() else 0.0
            pnl = 0.0 if not np.isfinite(pnl) else pnl
        else:
            pnl = 0.0
        # rebalance at t
        s = sig.loc[t]
        keep = {c for c in held if np.isfinite(s.get(c, np.nan)) and s[c] >= exit_ and np.isfinite(spot.at[t, c]) and np.isfinite(perp.at[t, c])}
        cands = s[(s > enter) & spot.loc[t].notna() & perp.loc[t].notna()].drop(list(keep), errors="ignore").sort_values(ascending=False)
        new = set(keep)
        for c in cands.index:
            if len(new) >= top_k:
                break
            new.add(c)
        changed = len(held ^ new)
        cost = changed / top_k * LEG_COST                   # each slot is 1/top_k of capital
        weight = len(held) / top_k                          # fraction of capital deployed
        r = (pnl * weight) / 2 - cost / 2                   # capital = 2x notional
        rets.append(r)
        n_held.append(len(new))
        costs.append(cost / 2)
        held = new
    return pd.Series(rets, index=idx[1:]), pd.Series(n_held, index=idx[1:]), pd.Series(costs, index=idx[1:])


def stats(r):
    eq = (1 + r).cumprod()
    yrs = len(r) / PER_YEAR
    return {"total_return_pct": round(100 * (eq.iloc[-1] - 1), 1), "cagr_pct": round(100 * (eq.iloc[-1] ** (1 / yrs) - 1), 1),
            "max_dd_pct": round(100 * float((eq / eq.cummax() - 1).min()), 1),
            "sharpe": round(float(r.mean() / r.std() * np.sqrt(PER_YEAR)), 2) if r.std() > 0 else 0.0}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spot, perp, fund = panel()
    print("avg annualised funding by coin (%):", (fund.mean() * PER_YEAR * 100).round(1).to_dict())
    rows = []
    for k in (1, 3, 5):
        for enter in (0.05, 0.10, 0.20):
            r, n, c = run(spot, perp, fund, k, enter)
            yearly = r.groupby(r.index.year).apply(lambda x: round(100 * ((1 + x).prod() - 1), 1)).to_dict()
            rows.append({"top_k": k, "enter_annual_pct": int(enter * 100), **stats(r),
                         "time_invested_pct": round(100 * (n > 0).mean(), 1), "costs_pct_total": round(100 * c.sum(), 1),
                         **{f"y{y}": v for y, v in yearly.items()}})
            print(rows[-1], flush=True)
    g = pd.DataFrame(rows)
    g.to_csv(OUT / "grid.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(g.to_string(index=False))


if __name__ == "__main__":
    main()
