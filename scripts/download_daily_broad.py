"""Daily candles for a broad, survivorship-reduced list of coins that were large at some point since 2020,
including ones that later collapsed or were delisted (LUNA, FTT, ...). Used by scripts/momentum.py --broad.
    python scripts/download_daily_broad.py [COINS...]"""
import sys
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import requests

from regime_lab.config import DATA_DIR, UNIVERSE
from regime_lab.data.binance_history import BASE, _fetch_zip, _parse, months_between

BROAD = UNIVERSE + """LUNA FTT EOS XTZ ATOM DOT FIL ICP MATIC POL THETA VET ALGO AXS SAND MANA SHIB ETC XMR NEO
IOTA ZIL WAVES KSM CRV AAVE SUSHI COMP MKR SNX YFI EGLD HBAR FTM GALA APE OP ARB APT PEPE WIF INJ TIA SEI
RUNE GRT CHZ ENJ BAT DASH QTUM ONT ICX OMG KAVA CELO ONE HNT LUNC 1INCH LRC STX IMX RNDR RENDER FET TON WLD
JUP ENA PENDLE TAO BONK FLOKI KAS TRUMP""".split()


def download(coin: str, s: requests.Session) -> pd.DataFrame:
    sym, frames = f"{coin}USDT", []
    today = datetime.now(timezone.utc).date()
    for y, m in months_between(date(2019, 12, 1), today):
        blob = _fetch_zip(f"{BASE}/monthly/klines/{sym}/1d/{sym}-1d-{y}-{m:02d}.zip", s)
        if blob is not None:
            frames.append(_parse(blob))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


if __name__ == "__main__":
    out = DATA_DIR / "daily_broad"
    out.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    for c in [a.upper() for a in sys.argv[1:]] or BROAD:
        df = download(c, s)
        if len(df):
            df.to_parquet(out / f"{c}USDT_1d.parquet", index=False)
        print(c, len(df), df.timestamp.min() if len(df) else "-", df.timestamp.max() if len(df) else "-", flush=True)
