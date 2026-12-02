"""Hard risk limits, enforced in code. Nothing an LLM writes can change these at run time."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from regime_lab import config as C
from regime_lab.strategy import TradePlan, risk_fraction


@dataclass
class RiskManager:
    risk_per_trade: float = C.RISK_PER_TRADE
    daily_drawdown_stop: float = C.DAILY_DRAWDOWN_STOP
    max_leverage: float = C.MAX_LEVERAGE
    max_positions: int = C.MAX_CONCURRENT_POSITIONS
    kill_file: Path = C.KILL_SWITCH_FILE
    killed: bool = False                    # in-memory KILL switch (dashboard button / tests)
    day: pd.Timestamp | None = None
    day_start_equity: float = 0.0
    shutdown_today: bool = False
    shutdown_days: list = field(default_factory=list)

    # ---- daily drawdown
    def on_bar(self, ts: pd.Timestamp, equity_mtm: float) -> bool:
        """Call at every bar close with marked-to-market equity. Returns True if a shutdown fires now."""
        d = ts.floor("D")
        if self.day is None or d != self.day:
            self.day, self.day_start_equity, self.shutdown_today = d, equity_mtm, False
        if not self.shutdown_today and equity_mtm <= self.day_start_equity * (1 - self.daily_drawdown_stop):
            self.shutdown_today = True
            self.shutdown_days.append(d)
            return True
        return False

    # ---- entry permission
    def can_enter(self, open_positions: int) -> tuple[bool, str]:
        if self.killed or self.kill_file.exists():
            return False, "KILL_SWITCH"
        if self.shutdown_today:
            return False, "DAILY_DRAWDOWN_SHUTDOWN"
        if open_positions >= self.max_positions:
            return False, "POSITION_LIMIT"
        return True, ""

    # ---- sizing
    def size(self, plan: TradePlan, equity: float, fee: float = C.FEE_RATE) -> tuple[float, float]:
        """Notional so that a stop-out loses at most risk_per_trade of equity, capped by max_leverage.
        Returns (notional, planned_loss_dollars)."""
        rf = risk_fraction(plan, fee)
        notional = min(equity * self.risk_per_trade / rf, equity * self.max_leverage)
        return notional, notional * rf

    def liquidation_price(self, plan: TradePlan) -> float | None:
        """Isolated-margin liquidation price when trading perps with margin = notional / max_leverage.
        None for unlevered spot longs (cannot be liquidated)."""
        L = self.max_leverage
        if plan.side == 1 and L <= 1:
            return None
        if plan.side == 1:
            return plan.entry * (1 - 1 / L + C.MAINTENANCE_MARGIN)
        return plan.entry * (1 + 1 / L - C.MAINTENANCE_MARGIN)
