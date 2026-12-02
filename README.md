# Regime Lab

A regime-switching crypto research bot, built step by step. **Paper trading only.** Nothing in this repo
holds API keys, places orders or touches a wallet.

## Plan

1. **Repo and data** (this step): download 15-minute price history for 17 coins from Binance, start
   collecting the same coins from Kraken, and check the data's quality.
2. **Regime Lab**: four-regime model (trend up, trend down, chop, squeeze), an 80% confidence gate,
   a hard risk manager, simulated trades with fees and slippage, a decision log and a dashboard.
3. **Honest testing**: out-of-sample backtest against simple baselines, a few weeks of live paper trading,
   and a Binance vs Kraken price-gap monitor to see whether arbitrage survives fees.
4. **Small real-money pilot**, only if step 3 passes and only with an explicit yes.

## Coins

BTC, ETH, BNB, XRP, SOL, TRX, ZEC, DOGE, LINK, ADA, XLM, BCH, NEAR, LTC, UNI, AVAX, SUI:
the top-30 coins by market cap (2 Dec 2026) that trade on both Binance and Kraken.
Left out: stablecoins and the gold token XAUt (they barely move), LEO and GRAM (on neither exchange),
HYPE, CC and XMR (Kraken only).

## Data sources (no keys needed)

| Venue | Source | History |
|---|---|---|
| Binance (`<COIN>USDT`) | Public archive `data.binance.vision`, SHA-256 checked | 3 years of 15m candles |
| Kraken (`<COIN>USD`) | Public `api.kraken.com/0/public/OHLC` | Only the last ~7.5 days per call, so each run appends; history grows over time |

Note: Binance's live API (`api.binance.com`) refuses requests from some locations, including the cloud
servers this was built on. The archive works everywhere. Live Binance prices for step 3 will need to run
from a machine in an allowed location (for example your own computer).

Data is not committed to git. Re-create it with the commands below.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_history.py      # all coins (about 10 minutes); or: python scripts/download_history.py BTC ETH
python scripts/check_data.py            # writes data/quality_report.csv
pytest -q
```

Run `download_history.py` at least once a week so the Kraken files have no holes.

## Layout

```
regime_lab/config.py              coins, pairs, interval
regime_lab/data/binance_history.py   Binance archive downloader (monthly + daily files, checksums)
regime_lab/data/kraken.py         Kraken recent candles + append/merge
regime_lab/data/quality.py        gap, duplicate, ordering and OHLC sanity checks
scripts/download_history.py       download everything
scripts/check_data.py             quality report
tests/                            unit tests
```

## Arbitrage: Binance vs Kraken gap monitor

Read-only. Measures the *executable* gap (buy at one exchange's ask, sell at the other's bid), converts
USDT to USD, and subtracts both taker fees (Binance 0.10%, Kraken Pro 0.40% at the lowest tier).
Assumes coins and cash already sit on both exchanges; rebalancing transfers are extra.

```bash
python scripts/arb_monitor.py          # run on your own computer; logs to arb_logs/
python scripts/arb_report.py           # after a few days: how often a gap beat the fees, and how deep
```
