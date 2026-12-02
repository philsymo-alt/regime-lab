"""Daily cross-sectional momentum, tested over Jan 2020 - Nov 2026 with rules fixed in advance.

Every Monday 00:00 UTC: rank coins listed for 60+ days by their past N-day return; hold the top K
equally if that return is positive, else cash. Optional crash filter: hold nothing while BTC is below
its 50-day average. Costs: 0.10% fee + 0.05% slippage on every unit of turnover.
No parameters are fitted: a grid of reasonable settings is shown to judge robustness, not to pick a winner.
    python scripts/momentum.py
SIMULATED RESULTS - PAPER TRADING.
"""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd

from regime_lab import config as C

COST = C.FEE_RATE + C.SLIPPAGE_RATE
OUT = C.ROOT / "runs" / "momentum"


def daily_closes() -> pd.DataFrame:
    cols = {}
    for c in C.UNIVERSE:
        d = pd.read_parquet(C.DATA_DIR / "binance" / f"{c}USDT_15m.parquet")
        cols[c] = d.set_index("timestamp").close.resample("1D").last()
    return pd.DataFrame(cols)


def broad_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily close and 30-day average USDT volume for the broad list. A gap of more than 7 days
    starts a new series (e.g. LUNA classic -> LUNA 2.0 reused the same symbol), so no return spans it."""
    px, vol = {}, {}
    for f in sorted((C.DATA_DIR / "daily_broad").glob("*_1d.parquet")):
        d = pd.read_parquet(f).set_index("timestamp")
        coin = f.stem.replace("USDT_1d", "")
        gap = d.index.to_series().diff() > pd.Timedelta(days=7)
        seg = gap.cumsum()
        for k, g in d.groupby(seg):
            name = coin if k == seg.iloc[-1] and k == 0 else f"{coin}#{k}"
            px[name] = g.close
            vol[name] = g.quote_volume
    px, vol = pd.DataFrame(px).sort_index(), pd.DataFrame(vol).sort_index()
    return px, vol.rolling(30, min_periods=30).mean()


def stats(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    yrs = len(r) / 365
    return {"total_return_pct": round(100 * (eq.iloc[-1] - 1), 1),
            "cagr_pct": round(100 * (eq.iloc[-1] ** (1 / yrs) - 1), 1),
            "max_dd_pct": round(100 * float((eq / eq.cummax() - 1).min()), 1),
            "sharpe": round(float(r.mean() / r.std() * np.sqrt(365)), 2) if r.std() > 0 else 0.0}


def backtest(px: pd.DataFrame, lookback: int, top: int, crash_filter: bool,
             liquid: pd.DataFrame | None = None) -> pd.Series:
    """liquid: optional boolean frame, True where a coin is in that day's tradable universe."""
    ret = px.pct_change(fill_method=None)
    mom = px / px.shift(lookback) - 1
    listed = px.notna().cumsum() >= 60
    btc_ok = px["BTC"] > px["BTC"].rolling(50).mean()
    w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    cur = pd.Series(0.0, index=px.columns)
    for t in px.index:
        if t.dayofweek == 0:                                   # Monday: rebalance at this close
            ok = listed.loc[t] if liquid is None else (listed.loc[t] & liquid.loc[t])
            m = mom.loc[t].where(ok).dropna()
            m = m[m > 0].nlargest(top)
            cur = pd.Series(0.0, index=px.columns)
            if len(m) and (not crash_filter or btc_ok.loc[t]):
                cur[m.index] = 1.0 / top                       # unfilled slots stay in cash
        w.loc[t] = cur
    held = w.shift(1).fillna(0)                                # weights decided at close t earn from t to t+1
    turnover = (w - w.shift(1).fillna(0)).abs().sum(axis=1).shift(1).fillna(0)
    # A coin whose data ends while held (delisted) is assumed sold at its last price: optimistic for crashes.
    return (held * ret.fillna(0)).sum(axis=1) - turnover * COST


def main(broad: bool):
    global OUT
    OUT = OUT.parent / ("momentum_broad" if broad else "momentum")
    OUT.mkdir(parents=True, exist_ok=True)
    liquid = None
    if broad:
        px, vol = broad_panel()
        px, vol = px[px.index >= "2020-01-01"], vol[vol.index >= "2020-01-01"]
        rank = vol.rank(axis=1, ascending=False)
        liquid = rank <= 20                                     # each day's top 20 by trailing 30d volume
        if "BTC" not in px:
            raise SystemExit("BTC missing from daily_broad")
    else:
        px = daily_closes()
    px = px[px.index >= "2020-01-01"]
    ret = px.pct_change(fill_method=None)
    universe = px.notna() if liquid is None else liquid
    ew = ret.where(universe.shift(1, fill_value=False)).mean(axis=1).fillna(0)   # equal weight of the universe
    results = {"buy_hold_btc": stats(ret["BTC"].fillna(0)), "equal_weight_daily_rebalanced": stats(ew)}
    rows = []
    for lb, k, cf in itertools.product([14, 30, 60], [3, 5], [False, True]):
        r = backtest(px, lb, k, cf, liquid)
        s = stats(r)
        yearly = r.groupby(r.index.year).apply(lambda x: round(100 * ((1 + x).prod() - 1), 1)).to_dict()
        rows.append({"lookback_days": lb, "top_k": k, "btc_crash_filter": cf, **s,
                     **{f"y{y}": v for y, v in yearly.items()}})
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "grid.csv", index=False)
    for name, r in (("buy_hold_btc", ret["BTC"].fillna(0)), ("equal_weight", ew)):
        yearly = r.groupby(r.index.year).apply(lambda x: round(100 * ((1 + x).prod() - 1), 1)).to_dict()
        results[name + "_yearly"] = {str(k): v for k, v in yearly.items()}
    (OUT / "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(grid.to_string(index=False))


if __name__ == "__main__":
    main("--broad" in sys.argv)
