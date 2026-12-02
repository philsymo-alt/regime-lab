"""Research playbooks (hypotheses, NOT validated rules) and single-trade mechanics.

Signals are computed at the CLOSE of bar t and filled at the OPEN of bar t+1.
side: +1 long, -1 short, 0 none.

TREND_UP   pullback:   close below EMA20 but above EMA96              -> long
TREND_DOWN rally fade: close above EMA20 but below EMA96              -> short
CHOP       range edge: close more than 1.5 std below its 12h average  -> long
                       close more than 1.5 std above its 12h average  -> short
SQUEEZE    breakout:   close above the prior 12h high                 -> long
                       close below the prior 12h low                  -> short
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from regime_lab import config as C
from regime_lab.config import FEE_RATE, SLIPPAGE_RATE


@dataclass(frozen=True)
class Playbook:
    name: str
    regime: str
    stop_atr: float     # stop distance in ATRs
    target_atr: float   # target distance in ATRs (CHOP uses the 12h average instead)
    max_hold: int       # bars
    hold_regime: bool = False   # True = exit when the asset's most likely regime changes (trend riding)


# Family "guide": the playbooks from the setup guide.
GUIDE_PLAYBOOKS = {
    "TREND_UP": Playbook("pullback", "TREND_UP", 2.0, 3.0, 48),
    "TREND_DOWN": Playbook("rally_fade", "TREND_DOWN", 2.0, 3.0, 48),
    "CHOP": Playbook("range_edge", "CHOP", 1.5, 0.0, 24),
    "SQUEEZE": Playbook("breakout", "SQUEEZE", 1.5, 3.0, 48),
}

# Family "ride": trend following. Long while TREND_UP lasts, short while TREND_DOWN lasts.
# Initial stop 2 ATR, no fixed target, exit when the regime changes or after max_hold bars.
RIDE_PLAYBOOKS = {
    "TREND_UP": Playbook("ride_up", "TREND_UP", 2.0, float("inf"), 400, True),
    "TREND_DOWN": Playbook("ride_down", "TREND_DOWN", 2.0, float("inf"), 400, True),
}

FAMILIES = {"guide": GUIDE_PLAYBOOKS, "ride": RIDE_PLAYBOOKS}
PLAYBOOKS = GUIDE_PLAYBOOKS   # active family; set_family() switches it


def set_family(name: str) -> None:
    global PLAYBOOKS
    PLAYBOOKS = FAMILIES[name]
    import sys
    for mod in ("regime_lab.estimates", "regime_lab.backtest"):
        if mod in sys.modules:
            sys.modules[mod].PLAYBOOKS = PLAYBOOKS


def signals(f: pd.DataFrame, family: str = "guide") -> pd.DataFrame:
    """Side of each playbook's signal at every bar (columns = regime names)."""
    if family == "ride":
        n = len(f)
        return pd.DataFrame({"TREND_UP": np.ones(n, int), "TREND_DOWN": -np.ones(n, int),
                             "CHOP": np.zeros(n, int), "SQUEEZE": np.zeros(n, int)})
    c = f["close"]
    z = (c - f["sma48"]) / f["std48"]
    up = ((c < f["ema20"]) & (c > f["ema96"])).astype(int)
    down = -((c > f["ema20"]) & (c < f["ema96"])).astype(int)
    chop = np.where(z < -1.5, 1, np.where(z > 1.5, -1, 0))
    sq = np.where(c > f["hh48"], 1, np.where(c < f["ll48"], -1, 0))
    out = pd.DataFrame({"TREND_UP": up, "TREND_DOWN": down, "CHOP": chop, "SQUEEZE": sq})
    return out.fillna(0).astype(int)


@dataclass
class TradePlan:
    side: int
    entry_idx: int
    entry: float       # fill price incl. slippage
    stop: float
    target: float
    max_hold: int
    hold_regime: str | None = None   # exit when the most likely regime is no longer this


def plan_trade(f: pd.DataFrame, t: int, side: int, pb: Playbook, slip: float = SLIPPAGE_RATE) -> TradePlan | None:
    """Plan made at close of bar t, filled at open of t+1. None if t+1 doesn't exist or ATR is missing."""
    if t + 1 >= len(f):
        return None
    atr = f["atr14"].iat[t]
    if not np.isfinite(atr) or atr <= 0:
        return None
    entry = f["open"].iat[t + 1] * (1 + slip * side)
    stop = entry - side * pb.stop_atr * atr
    if pb.regime == "CHOP" and pb.name == "range_edge":
        target = f["sma48"].iat[t]
        if side * (target - entry) <= 0:     # already past the mean at the fill: no edge left
            return None
    else:
        target = entry + side * pb.target_atr * atr
    if stop <= 0:
        return None
    return TradePlan(side, t + 1, entry, stop, target, pb.max_hold, pb.regime if pb.hold_regime else None)


def check_exit(plan: TradePlan, i: int, o: float, h: float, lo: float, c: float, slip: float = SLIPPAGE_RATE,
               top_regime: str | None = None):
    """Exit test for bar i. Returns (price, reason) or None. Conservative: if stop and target are both
    inside one bar, the stop is assumed to hit first. A gap through the stop fills at the (worse) open."""
    s = plan.side
    if s == 1:
        if i > plan.entry_idx and o <= plan.stop:
            return o * (1 - slip), "gap_stop"
        if lo <= plan.stop:
            return plan.stop * (1 - slip), "stop"
        if h >= plan.target:
            return plan.target * (1 - slip), "target"
    else:
        if i > plan.entry_idx and o >= plan.stop:
            return o * (1 + slip), "gap_stop"
        if h >= plan.stop:
            return plan.stop * (1 + slip), "stop"
        if lo <= plan.target:
            return plan.target * (1 + slip), "target"
    if plan.hold_regime is not None and top_regime is not None and top_regime != plan.hold_regime:
        return c * (1 - slip * s), "regime_change"
    if i >= plan.entry_idx + plan.max_hold - 1:
        return c * (1 - slip * s), "time"
    return None


def net_return(plan: TradePlan, exit_price: float, bars_held: int, fee: float = FEE_RATE,
               funding_per_8h: float = 0.0) -> float:
    """Net return on notional after fees on both sides and funding."""
    gross = plan.side * (exit_price - plan.entry) / plan.entry
    return gross - 2 * fee - funding_per_8h * bars_held / C.bars_per_8h()


def risk_fraction(plan: TradePlan, fee: float = FEE_RATE, slip: float = SLIPPAGE_RATE) -> float:
    """Planned loss per unit notional if the stop is hit: distance + both fees + exit slippage."""
    return abs(plan.entry - plan.stop) / plan.entry + 2 * fee + slip


def simulate_trade(f: pd.DataFrame, plan: TradePlan, funding_per_8h: float = 0.0, fee: float = FEE_RATE,
                   top: np.ndarray | None = None):
    """Run one trade to its exit on its own (used for estimating each playbook's track record)."""
    o, h, lo, c = (f[k].to_numpy() for k in ("open", "high", "low", "close"))
    for i in range(plan.entry_idx, min(len(f), plan.entry_idx + plan.max_hold)):
        ex = check_exit(plan, i, o[i], h[i], lo[i], c[i], top_regime=None if top is None else top[i])
        if ex:
            price, reason = ex
            bars = i - plan.entry_idx + 1
            r = net_return(plan, price, bars, fee=fee, funding_per_8h=funding_per_8h)
            return i, price, reason, r
    return None
