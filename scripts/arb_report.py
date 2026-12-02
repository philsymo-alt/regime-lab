"""Summarise arb_logs/: how often, how big and how deep any after-fee gap was, per coin.

    python scripts/arb_report.py                       # default fees: Binance 0.10%, Kraken 0.40% taker
    python scripts/arb_report.py --kraken-fee 0.25     # e.g. Kraken maker / higher volume tier
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from regime_lab.arb.gaps import BINANCE_FEE, KRAKEN_FEE
from regime_lab.config import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--binance-fee", type=float, default=100 * BINANCE_FEE, help="percent per trade")
ap.add_argument("--kraken-fee", type=float, default=100 * KRAKEN_FEE, help="percent per trade")
a = ap.parse_args()

files = sorted((ROOT / "arb_logs").glob("gaps_*.csv"))
if not files:
    sys.exit("No logs yet. Run scripts/arb_monitor.py first.")
d = pd.concat(pd.read_csv(f) for f in files)
d["net"] = d.gross_gap_pct - a.binance_fee - a.kraken_fee
snaps = d.timestamp.nunique()
g = d.groupby("coin").agg(snapshots=("net", "size"), median_gross=("gross_gap_pct", "median"),
                          best_gross=("gross_gap_pct", "max"), best_net=("net", "max"),
                          times_net_positive=("net", lambda x: int((x > 0).sum())))
pos = d[d.net > 0]
g["profit_if_all_taken_usd"] = pos.assign(p=pos.net / 100 * pos.size_usd).groupby("coin").p.sum()
g = g.fillna(0).sort_values("best_net", ascending=False)
print(f"{snaps} snapshots from {d.timestamp.min()} to {d.timestamp.max()}; fees {a.binance_fee}% + {a.kraken_fee}%")
print(g.round(4).to_string())
print("\nprofit_if_all_taken is an upper bound: it assumes every positive snapshot was filled at top-of-book size,"
      " with no latency, no competition and no rebalancing cost.")
