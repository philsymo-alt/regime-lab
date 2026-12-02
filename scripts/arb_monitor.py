"""Live Binance vs Kraken gap monitor. Run on your own computer (Binance blocks some cloud regions).
Read-only public data, no keys, places no orders.

    python scripts/arb_monitor.py                 # every 15 s, until Ctrl+C
    python scripts/arb_monitor.py --every 30 --alert 0.0

Logs every snapshot to arb_logs/gaps_YYYY-MM-DD.csv and prints any coin whose gap after both
taker fees is above --alert (percent). Leave it running for days, then: python scripts/arb_report.py
"""
import argparse
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

from regime_lab.arb.gaps import fetch_binance, fetch_kraken, gaps
from regime_lab.config import ROOT

LOG_DIR = ROOT / "arb_logs"
FIELDS = ["timestamp", "coin", "direction", "gross_gap_pct", "net_gap_pct", "size_usd",
          "binance_spread_pct", "kraken_spread_pct", "usdt_usd"]


def main(every: float, alert: float) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    s = requests.Session()
    print(f"Monitoring {datetime.now():%H:%M:%S}. Logging to {LOG_DIR}. Ctrl+C to stop.")
    while True:
        t0 = time.time()
        now = datetime.now(timezone.utc)
        try:
            b = fetch_binance(s)
            k, usdt = fetch_kraken(s)
            rows = gaps(b, k, usdt)
        except Exception as e:
            print(f"{now:%H:%M:%S} fetch failed: {e}")
            time.sleep(every)
            continue
        path = LOG_DIR / f"gaps_{now:%Y-%m-%d}.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            if new:
                w.writeheader()
            for r in rows:
                w.writerow({"timestamp": now.isoformat(timespec="seconds"), **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, "usdt_usd": usdt})
        best = max(rows, key=lambda r: r["net_gap_pct"]) if rows else None
        hits = [r for r in rows if r["net_gap_pct"] > alert]
        line = f"{now:%H:%M:%S} {len(rows)} coins, best net {best['net_gap_pct']:+.3f}% ({best['coin']})" if best else "no data"
        print(line + ("".join(f"\n   >> {r['coin']}: {r['direction']}, net {r['net_gap_pct']:+.3f}%, size ${r['size_usd']:.0f}" for r in hits)))
        time.sleep(max(0.0, every - (time.time() - t0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=float, default=15, help="seconds between snapshots")
    ap.add_argument("--alert", type=float, default=0.0, help="print coins with net gap above this percent")
    a = ap.parse_args()
    try:
        main(a.every, a.alert)
    except KeyboardInterrupt:
        print("stopped")
