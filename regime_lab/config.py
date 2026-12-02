"""Project-wide settings. Paper trading only: nothing here places orders."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

INTERVAL = "15m"
INTERVAL_MINUTES = 15
HISTORY_YEARS = 3

# Top-30 by market cap (2026-12-02) that trade on BOTH Binance and Kraken.
# Left out: stablecoins (USDT, USDC, USDe, DAI, RLUSD, USDG, USD1), gold token XAUt,
# LEO and GRAM (on neither), HYPE, CC and XMR (Kraken only).
UNIVERSE = [
    "BTC", "ETH", "BNB", "XRP", "SOL", "TRX", "ZEC", "DOGE", "LINK",
    "ADA", "XLM", "BCH", "NEAR", "LTC", "UNI", "AVAX", "SUI",
]

# Binance trades these against USDT.
BINANCE_QUOTE = "USDT"

# Kraken pair names (USD quote, the deepest books on Kraken). Kraken uses XBT for BTC, XDG for DOGE.
KRAKEN_PAIRS = {
    "BTC": "XBTUSD", "ETH": "ETHUSD", "BNB": "BNBUSD", "XRP": "XRPUSD", "SOL": "SOLUSD",
    "TRX": "TRXUSD", "ZEC": "ZECUSD", "DOGE": "XDGUSD", "LINK": "LINKUSD", "ADA": "ADAUSD",
    "XLM": "XLMUSD", "BCH": "BCHUSD", "NEAR": "NEARUSD", "LTC": "LTCUSD", "UNI": "UNIUSD",
    "AVAX": "AVAXUSD", "SUI": "SUIUSD",
}

CANDLE_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "quote_volume", "trades"]
