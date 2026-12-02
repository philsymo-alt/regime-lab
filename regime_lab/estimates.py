"""Each playbook's historical track record per asset, measured on the TRAINING window only.

Trades are simulated one at a time (no overlap per asset) whenever the regime gate passes and
the playbook fires. Results are in R (net P&L divided by the planned loss at the stop).
Fewer than MIN_TRADES_FOR_ESTIMATE trades -> UNESTIMATED, and the bot will not trade it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from regime_lab.config import MIN_TRADES_FOR_ESTIMATE, POSTERIOR_THRESHOLD, REGIME_NAMES
from regime_lab.strategy import PLAYBOOKS, plan_trade, risk_fraction, simulate_trade


def kelly(p: float, b: float) -> float:
    """Kelly fraction for win probability p and payoff ratio b. Shown for education only."""
    if b <= 0:
        return float("nan")
    return (p * b - (1 - p)) / b


def gated_regime(post: pd.DataFrame, threshold: float = POSTERIOR_THRESHOLD) -> pd.Series:
    """Most likely regime per bar, or UNCLEAR if its posterior is below the threshold."""
    p = post[REGIME_NAMES]
    top = p.idxmax(axis=1)
    return top.where(p.max(axis=1) >= threshold, "UNCLEAR")


def track_record(coin: str, f: pd.DataFrame, post: pd.DataFrame, sig: pd.DataFrame,
                 start: int, end: int, funding_per_8h: float, fee: float) -> list[dict]:
    regime = gated_regime(post).to_numpy()
    top = post[REGIME_NAMES].idxmax(axis=1).to_numpy()
    rows, t = [], start
    while t < end - 1:
        r = regime[t]
        side = int(sig[r].iat[t]) if r in PLAYBOOKS else 0
        if side == 0:
            t += 1
            continue
        pb = PLAYBOOKS[r]
        plan = plan_trade(f, t, side, pb)
        res = simulate_trade(f, plan, funding_per_8h, fee, top) if plan else None
        if res is None or res[0] >= end:
            t += 1
            continue
        exit_idx, _, reason, ret = res
        rows.append({"coin": coin, "regime": r, "playbook": pb.name, "side": side,
                     "R": ret / risk_fraction(plan, fee), "reason": reason})
        t = exit_idx + 1
    return rows


def summarise(trades: pd.DataFrame) -> pd.DataFrame:
    """One row per (coin, regime, side): n, win rate, payoff, EV in R, Kelly, status."""
    out = []
    for (coin, regime, side), g in trades.groupby(["coin", "regime", "side"]):
        n = len(g)
        wins, losses = g.loc[g.R > 0, "R"], g.loc[g.R <= 0, "R"]
        p = len(wins) / n
        b = (wins.mean() / -losses.mean()) if len(wins) and len(losses) and losses.mean() < 0 else np.nan
        ev = g.R.mean()
        status = "UNESTIMATED" if n < MIN_TRADES_FOR_ESTIMATE else ("POSITIVE_EV" if ev > 0 else "NEGATIVE_EV")
        k = kelly(p, b) if np.isfinite(b) else np.nan
        out.append({"coin": coin, "regime": regime, "playbook": PLAYBOOKS[regime].name, "side": side,
                    "n": n, "win_rate": p, "payoff_b": b, "ev_R": ev, "kelly": k, "half_kelly": k / 2,
                    "status": status})
    return pd.DataFrame(out)
