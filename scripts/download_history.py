"""Download Binance 15m history for the whole universe and refresh Kraken's recent candles.

Usage:
    python scripts/download_history.py            # all coins, 3 years
    python scripts/download_history.py BTC ETH    # just these coins
Writes data/binance/<COIN>USDT_15m.parquet and data/kraken/<COIN>USD_15m.parquet.
"""
import sys
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import requests

from regime_lab.config import DATA_DIR, HISTORY_YEARS, KRAKEN_PAIRS, UNIVERSE
from regime_lab.data import binance_history, kraken


def main(coins: list[str], years: int = HISTORY_YEARS) -> None:
    today = datetime.now(timezone.utc).date()
    start = date(today.year - years, today.month, 1)
    (DATA_DIR / "binance").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "kraken").mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    for coin in coins:
        df = binance_history.download_symbol(coin, start, today, s)
        df.to_parquet(DATA_DIR / "binance" / f"{coin}USDT_15m.parquet", index=False)
        print(f"binance {coin}: {len(df)} candles {df['timestamp'].min()} -> {df['timestamp'].max()}")
        path = DATA_DIR / "kraken" / f"{coin}USD_15m.parquet"
        existing = pd.read_parquet(path) if path.exists() else None
        try:
            k = kraken.merge(existing, kraken.fetch_recent(coin, s))
            k.to_parquet(path, index=False)
            print(f"kraken  {coin}: {len(k)} candles {k['timestamp'].min()} -> {k['timestamp'].max()}")
        except Exception as e:  # keep going; report at the end
            print(f"kraken  {coin}: FAILED {e}")


if __name__ == "__main__":
    years = HISTORY_YEARS
    argv = sys.argv[1:]
    if argv and argv[0].startswith("--years="):
        years = int(argv.pop(0).split("=")[1])
    args = [a.upper() for a in argv] or UNIVERSE
    unknown = [a for a in args if a not in KRAKEN_PAIRS]
    if unknown:
        sys.exit(f"not in universe: {unknown}")
    main(args, years)
