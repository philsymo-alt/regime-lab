"""Project-wide settings. Paper trading only: nothing here places orders."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

INTERVAL = "15m"            # raw download interval
INTERVAL_MINUTES = 15
BAR_MINUTES = 15            # bar size the lab runs on (15, 60 or 240); set by scripts/build_lab.py --bar


def bars_per_8h() -> float:
    return 480 / BAR_MINUTES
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

# ---------------------------------------------------------------- Step 2: Regime Lab
import pandas as _pd

# Chronological splits. TEST is held back untouched until step 3.
TRAIN_START = _pd.Timestamp("2023-12-01", tz="UTC")
TRAIN_END = _pd.Timestamp("2025-12-01", tz="UTC")     # exclusive
VAL_END = _pd.Timestamp("2026-06-01", tz="UTC")       # exclusive; validation = TRAIN_END..VAL_END
TEST_END = _pd.Timestamp("2026-12-02", tz="UTC")      # exclusive; test = VAL_END..TEST_END (step 3)

N_REGIMES = 4
REGIME_NAMES = ["TREND_UP", "TREND_DOWN", "CHOP", "SQUEEZE"]
HMM_FEATURES = ["trend_32", "ma_dist", "log_vol_16", "vol_ratio"]
POSTERIOR_THRESHOLD = 0.80     # regime-classification confidence, NOT a trade win probability
HMM_SEED = 7
HMM_ITER = 60

# Costs (per side). Binance spot taker 0.10%. Kraken Pro starts at 0.40% taker / 0.25% maker.
FEE_RATE = 0.0010
SLIPPAGE_RATE = 0.0005

# Virtual account and hard risk limits (enforced in code, never by an LLM).
START_EQUITY = 250.0
RISK_PER_TRADE = 0.01          # max modeled loss per trade, fraction of equity
DAILY_DRAWDOWN_STOP = 0.03     # stop trading for the rest of the UTC day
MAX_CONCURRENT_POSITIONS = 1
MAX_LEVERAGE = 1.0             # notional never above equity
MIN_TRADES_FOR_ESTIMATE = 30   # fewer historical trades than this -> UNESTIMATED, skipped
KILL_SWITCH_FILE = ROOT / "KILL"   # create this file to stop all new entries
# Perpetual futures (needed for shorts or leverage): typical funding 0.01% per 8h, charged both ways
# as a conservative assumption. Isolated-margin maintenance margin rate for the liquidation check.
FUNDING_PER_8H = 0.0001
# Binance USD-M perpetual futures, regular tier: taker 0.05%, maker 0.02%. We assume taker.
PERP_FEE_RATE = 0.0005
MAINTENANCE_MARGIN = 0.005
