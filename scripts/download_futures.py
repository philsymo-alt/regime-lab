"""Download perp funding history and 1h perp prices for the universe, Dec 2019 to last month.
    python scripts/download_futures.py [COINS...]"""
import sys
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import requests

from regime_lab.config import DATA_DIR, UNIVERSE
from regime_lab.data import binance_futures as bf

coins = [a.upper() for a in sys.argv[1:]] or UNIVERSE
out = DATA_DIR / "futures"
out.mkdir(parents=True, exist_ok=True)
today = datetime.now(timezone.utc).date()
s = requests.Session()
for c in coins:
    f = bf.funding(c, date(2019, 12, 1), today, s)
    k = bf.klines_1h(c, date(2019, 12, 1), today, s)
    f.to_parquet(out / f"{c}_funding.parquet", index=False)
    k.to_parquet(out / f"{c}_perp_1h.parquet", index=False)
    print(c, len(f), "funding events", f.timestamp.min() if len(f) else None, "|", len(k), "perp bars")
