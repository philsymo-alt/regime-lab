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
## Step 2: Regime Lab

```bash
pip install -r requirements.txt
python scripts/build_lab.py     # ~2 minutes: train HMM, posteriors, estimates, 8 paper-trading variants
streamlit run app.py            # dashboard
```

- `regime_lab/features.py`: causal features (8h trend, distance from 24h EMA, 4h volatility, volatility compression).
- `regime_lab/hmm.py`: 4-state Gaussian HMM. Trained (hmmlearn) on Dec 2023 – Nov 2025 only; our own forward filter for live posteriors, tested against brute force.
- `regime_lab/strategy.py`: research playbooks per regime, long and short, with explicit stops, targets and time exits.
- `regime_lab/estimates.py`: each playbook's track record per coin on the training window; < 30 trades = UNESTIMATED.
- `regime_lab/risk.py`: hard limits: 1% risk per trade, 3% daily stop, one position, leverage cap, liquidation price, kill switch (`touch KILL`).
- `regime_lab/backtest.py`: portfolio simulator with fees, slippage, funding and a full decision log.
- Splits: train Dec 2023 – Nov 2025, validation Dec 2025 – May 2026, **test Jun – Dec 2026 untouched until step 3**.
- Costs: Binance spot 0.10% per side; perps 0.05% per side + 0.01% funding per 8h; 0.05% slippage per side.

### Bar size and playbook family

```bash
python scripts/build_lab.py --bar 60 --family ride     # 15, 60 or 240 minutes; "guide" or "ride"
```
`ride` = trend following: long while an asset is in TREND_UP (short in TREND_DOWN), 2 ATR initial stop,
exit when the most likely regime changes. Results land in `runs/<bar>m_<family>/`; the dashboard lets you pick a run.

## Walk-forward (rolling) test

```bash
python scripts/download_history.py --years=7     # history back to Dec 2019
python scripts/walk_forward.py --bar 60 --family ride     # families: guide, ride, filter
```
Retrain the HMM and playbook estimates on the previous 24 months, test on the next 3 months, step 3 months
(19 unseen windows, Jan 2022 – Oct 2026). `filter` = hold an equal-weight basket, but each coin only while
its regime is not TREND_DOWN.

## New strategy tests (rules fixed in advance, Jan 2020 – Nov 2026)

```bash
python scripts/download_futures.py        # perp funding + 1h perp prices
python scripts/download_daily_broad.py    # daily candles for 92 past/present large coins (incl. LUNA, FTT)
python scripts/carry.py                   # funding-rate carry: long spot + short perp
python scripts/momentum.py --broad        # weekly cross-sectional momentum on each week's top-20-by-volume coins
python scripts/btc_trend.py               # reference: BTC only above its 50-day average
```
python scripts/trend_basket.py [--pit]    # 50-day rule on a 5-coin basket (fixed today's top 5, or point-in-time top 5)
