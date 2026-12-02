"""Portfolio paper-trading simulator across all assets. SIMULATED RESULTS - PAPER TRADING.

At each bar close: update the open position, mark equity to market, apply the daily drawdown
stop, then (if flat and allowed) collect candidates from every asset, veto UNCLEAR regimes,
UNESTIMATED and negative-EV playbooks, rank the rest by estimated EV and enter the best one
at the next bar's open. Every decision is logged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from regime_lab import config as C
from regime_lab.estimates import gated_regime
from regime_lab.risk import RiskManager
from regime_lab.strategy import PLAYBOOKS, check_exit, plan_trade


@dataclass(frozen=True)
class Variant:
    name: str
    allow_shorts: bool
    max_leverage: float
    require_positive_ev: bool = True   # False = research mode: trade every gated signal to see what happens

    @property
    def uses_perps(self) -> bool:      # shorts or leverage need perpetual futures
        return self.allow_shorts or self.max_leverage > 1

    @property
    def fee(self) -> float:
        return C.PERP_FEE_RATE if self.uses_perps else C.FEE_RATE

    @property
    def funding(self) -> float:
        return C.FUNDING_PER_8H if self.uses_perps else 0.0


VARIANTS = [
    Variant("long_only_1x", False, 1.0),
    Variant("long_short_1x", True, 1.0),
    Variant("long_only_3x", False, 3.0),
    Variant("long_short_3x", True, 3.0),
    # Research mode: ignore the EV veto, to check out of sample whether the veto was right.
    Variant("research_long_only_1x", False, 1.0, False),
    Variant("research_long_short_1x", True, 1.0, False),
    Variant("research_long_only_3x", False, 3.0, False),
    Variant("research_long_short_3x", True, 3.0, False),
]


def run(variant: Variant, data: dict, estimates: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
        model_version: str, risk: RiskManager | None = None):
    """data: coin -> {"f": features, "post": posteriors, "sig": signals} on one shared timeline."""
    coins = list(data)
    ts = pd.to_datetime(data[coins[0]]["f"]["timestamp"]).reset_index(drop=True)
    for c in coins:
        assert (pd.to_datetime(data[c]["f"]["timestamp"]).reset_index(drop=True) == ts).all(), f"{c} timeline differs"
    idx = np.where((ts >= start) & (ts < end))[0]
    i0, i1 = int(idx[0]), int(idx[-1]) + 1

    risk = risk or RiskManager(max_leverage=variant.max_leverage)
    est = {(r.coin, r.regime, r.side): r for r in estimates.itertuples()}
    arr = {c: {k: data[c]["f"][k].to_numpy() for k in ("open", "high", "low", "close")} for c in coins}
    regime = {c: gated_regime(data[c]["post"]).to_numpy() for c in coins}
    pmax = {c: data[c]["post"][C.REGIME_NAMES].max(axis=1).to_numpy() for c in coins}
    top = {c: data[c]["post"][C.REGIME_NAMES].idxmax(axis=1).to_numpy() for c in coins}

    cash = C.START_EQUITY
    pos = None   # dict: coin, plan, notional, planned_loss, liq, regime, ev
    trades, decisions, equity_rows = [], [], []

    def close_position(i, price, reason):
        nonlocal cash, pos
        p = pos["plan"]
        bars = i - p.entry_idx + 1
        gross = p.side * (price - p.entry) / p.entry * pos["notional"]
        fees = 2 * variant.fee * pos["notional"]
        funding = variant.funding * bars / C.bars_per_8h() * pos["notional"]
        pnl = gross - fees - funding
        if reason == "liquidated":
            pnl = -pos["notional"] / variant.max_leverage - fees   # margin lost
        cash += pnl
        trades.append({"coin": pos["coin"], "regime": pos["regime"], "side": "long" if p.side == 1 else "short",
                       "entry_time": ts[p.entry_idx], "exit_time": ts[i], "entry": p.entry, "stop": p.stop,
                       "target": p.target, "exit": price, "exit_reason": reason, "bars": bars,
                       "notional": pos["notional"], "leverage_used": pos["notional"] / max(cash - pnl, 1e-9),
                       "planned_loss": pos["planned_loss"], "fees": fees, "funding": funding, "pnl": pnl,
                       "R": pnl / pos["planned_loss"], "ev_R_estimate": pos["ev"], "equity_after": cash,
                       "model_version": model_version})
        pos = None

    for i in range(i0, i1):
        # 1) manage the open position on bar i
        if pos is not None and i >= pos["plan"].entry_idx:
            a = arr[pos["coin"]]
            liq = pos["liq"]
            p = pos["plan"]
            if liq is not None and ((p.side == 1 and a["low"][i] <= liq) or (p.side == -1 and a["high"][i] >= liq)) \
                    and not ((p.side == 1 and a["low"][i] <= p.stop and p.stop > liq) or
                             (p.side == -1 and a["high"][i] >= p.stop and p.stop < liq)):
                close_position(i, liq, "liquidated")
            else:
                ex = check_exit(p, i, a["open"][i], a["high"][i], a["low"][i], a["close"][i],
                                top_regime=top[pos["coin"]][i])
                if ex:
                    close_position(i, *ex)
        # 2) mark to market and the daily drawdown stop
        mtm = cash
        if pos is not None and i >= pos["plan"].entry_idx:
            p = pos["plan"]
            mtm += p.side * (arr[pos["coin"]]["close"][i] - p.entry) / p.entry * pos["notional"]
        if risk.on_bar(ts[i], mtm) and pos is not None:
            if i >= pos["plan"].entry_idx:
                close_position(i, arr[pos["coin"]]["close"][i] * (1 - C.SLIPPAGE_RATE * pos["plan"].side), "daily_stop")
            else:
                pos = None     # not filled yet: cancel
            mtm = cash
            decisions.append({"timestamp": ts[i], "coin": "*", "decision": "SHUTDOWN",
                              "reason": "daily drawdown limit hit; flat until next UTC day"})
        equity_rows.append((ts[i], mtm))

        # 3) look for new entries at this close
        cands = []
        for c in coins:
            top_r = top[c][i]
            sig = int(data[c]["sig"][top_r].iat[i]) if top_r in PLAYBOOKS else 0
            if sig == 0:
                continue
            row = {"timestamp": ts[i], "coin": c, "regime": top_r, "posterior": round(float(pmax[c][i]), 4),
                   "side": "long" if sig == 1 else "short", "model_version": model_version}
            if regime[c][i] == "UNCLEAR":
                decisions.append({**row, "decision": "SKIP", "reason": f"UNCLEAR: posterior {pmax[c][i]:.2f} < {C.POSTERIOR_THRESHOLD}"})
                continue
            if sig == -1 and not variant.allow_shorts:
                decisions.append({**row, "decision": "SKIP", "reason": "SHORTS_DISABLED"})
                continue
            e = est.get((c, top_r, sig))
            if e is None or e.status == "UNESTIMATED":
                decisions.append({**row, "decision": "SKIP", "reason": "UNESTIMATED: too few historical trades"})
                continue
            if e.ev_R <= 0 and variant.require_positive_ev:
                decisions.append({**row, "decision": "SKIP", "reason": f"NEGATIVE_EV: {e.ev_R:+.3f}R"})
                continue
            cands.append((e.ev_R, c, sig, row))
        if not cands:
            continue
        cands.sort(key=lambda x: -x[0])
        ok, why = risk.can_enter(0 if pos is None else 1)
        for rank, (ev, c, sig, row) in enumerate(cands):
            if not ok:
                decisions.append({**row, "ev_R": ev, "decision": "SKIP", "reason": why})
                continue
            if rank > 0:
                decisions.append({**row, "ev_R": ev, "decision": "SKIP", "reason": "RANKED_BELOW_BEST"})
                continue
            plan = plan_trade(data[c]["f"], i, sig, PLAYBOOKS[row["regime"]])
            if plan is None or plan.entry_idx >= i1:
                decisions.append({**row, "ev_R": ev, "decision": "SKIP", "reason": "NO_VALID_PLAN"})
                continue
            notional, planned = risk.size(plan, cash, variant.fee)
            pos = {"coin": c, "plan": plan, "notional": notional, "planned_loss": planned,
                   "liq": risk.liquidation_price(plan) if variant.uses_perps else None,
                   "regime": row["regime"], "ev": ev}
            decisions.append({**row, "ev_R": ev, "decision": "ENTER",
                              "reason": f"best EV {ev:+.3f}R; notional ${notional:.2f}, max planned loss ${planned:.2f}"})
    if pos is not None and pos["plan"].entry_idx < i1:
        close_position(i1 - 1, arr[pos["coin"]]["close"][i1 - 1], "end_of_period")
        equity_rows[-1] = (ts[i1 - 1], cash)

    eq = pd.DataFrame(equity_rows, columns=["timestamp", "equity"])
    return pd.DataFrame(trades), pd.DataFrame(decisions), eq, risk


def summary(trades: pd.DataFrame, eq: pd.DataFrame, decisions: pd.DataFrame) -> dict:
    e = eq["equity"]
    dd = (e / e.cummax() - 1).min()
    n = len(trades)
    skips = decisions[decisions.decision == "SKIP"]["reason"].str.split(":").str[0].value_counts().to_dict() if len(decisions) else {}
    return {
        "start_equity": C.START_EQUITY, "end_equity": round(float(e.iloc[-1]), 2),
        "return_pct": round(100 * (e.iloc[-1] / C.START_EQUITY - 1), 2),
        "max_drawdown_pct": round(100 * float(dd), 2),
        "trades": n,
        "win_rate": round(float((trades.pnl > 0).mean()), 3) if n else None,
        "avg_R": round(float(trades.R.mean()), 3) if n else None,
        "fees_paid": round(float(trades.fees.sum()), 2) if n else 0,
        "funding_paid": round(float(trades.funding.sum()), 2) if n else 0,
        "liquidations": int((trades.exit_reason == "liquidated").sum()) if n else 0,
        "shutdown_days": int((decisions.decision == "SHUTDOWN").sum()) if len(decisions) else 0,
        "max_leverage_used": round(float(trades.leverage_used.max()), 2) if n else 0,
        "skips": skips,
    }
