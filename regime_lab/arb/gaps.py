"""Binance vs Kraken executable price gaps. Read-only: uses public order-book tops, places nothing.

An executable gap uses the prices you could actually trade at right now:
  Buy on Binance at its ASK, sell on Kraken at its BID:   gap = kraken_bid / binance_ask - 1
  Buy on Kraken at its ASK, sell on Binance at its BID:   gap = binance_bid / kraken_ask - 1
Binance quotes in USDT, Kraken in USD, so Binance prices are converted with Kraken's USDT/USD price.
The model assumes coins and cash are pre-positioned on both exchanges (no transfers per trade),
so the cost is one taker fee on each exchange. Periodic rebalancing transfers are extra.
"""
from __future__ import annotations

from dataclasses import dataclass

import requests

from regime_lab.config import KRAKEN_PAIRS, UNIVERSE

BINANCE_FEE = 0.0010      # spot taker, regular tier (0.075% if paying fees in BNB)
KRAKEN_FEE = 0.0040       # Kraken Pro taker at the lowest volume tier (maker 0.25%)


@dataclass
class Quote:
    bid: float
    ask: float
    bid_size: float
    ask_size: float


def fetch_binance(session: requests.Session) -> dict[str, Quote]:
    """Top of book for every universe coin vs USDT, one request. Blocked from some regions (incl. US clouds)."""
    r = session.get("https://api.binance.com/api/v3/ticker/bookTicker", timeout=10)
    r.raise_for_status()
    want = {f"{c}USDT": c for c in UNIVERSE}
    out = {}
    for row in r.json():
        c = want.get(row["symbol"])
        if c:
            out[c] = Quote(float(row["bidPrice"]), float(row["askPrice"]), float(row["bidQty"]), float(row["askQty"]))
    return out


def fetch_kraken(session: requests.Session) -> tuple[dict[str, Quote], float]:
    """Top of book for every universe coin vs USD plus the USDT/USD mid price, one request."""
    pairs = list(KRAKEN_PAIRS.values()) + ["USDTUSD"]
    r = session.get("https://api.kraken.com/0/public/Ticker", params={"pair": ",".join(pairs)}, timeout=10)
    r.raise_for_status()
    body = r.json()
    if body.get("error"):
        raise RuntimeError(body["error"])
    res = body["result"]
    by_alt = {}
    for key, v in res.items():
        by_alt[key] = Quote(float(v["b"][0]), float(v["a"][0]), float(v["b"][2]), float(v["a"][2]))
    out, usdt = {}, None
    for coin, pair in KRAKEN_PAIRS.items():
        q = _match(by_alt, pair)
        if q:
            out[coin] = q
    uq = _match(by_alt, "USDTUSD")
    if uq:
        usdt = (uq.bid + uq.ask) / 2
    return out, usdt


def _match(by_key: dict, pair: str):
    """Kraken returns legacy keys for some pairs (XXBTZUSD for XBTUSD, USDTZUSD for USDTUSD)."""
    if pair in by_key:
        return by_key[pair]
    base, quote = pair[:-3], pair[-3:]
    for k in (f"X{base}Z{quote}", f"{base}Z{quote}", f"X{base}{quote}"):
        if k in by_key:
            return by_key[k]
    return None


def gaps(binance: dict[str, Quote], kraken: dict[str, Quote], usdt_usd: float,
         fee_binance: float = BINANCE_FEE, fee_kraken: float = KRAKEN_FEE) -> list[dict]:
    """Gross and net executable gaps for both directions, per coin. Net = gross - both taker fees.
    Size = the most you could trade at those prices (smaller top-of-book side), in USD."""
    rows = []
    cost = fee_binance + fee_kraken
    for coin in UNIVERSE:
        b, k = binance.get(coin), kraken.get(coin)
        if not b or not k or not usdt_usd:
            continue
        b_bid, b_ask = b.bid * usdt_usd, b.ask * usdt_usd
        buy_b_sell_k = k.bid / b_ask - 1
        buy_k_sell_b = b_bid / k.ask - 1
        if buy_b_sell_k >= buy_k_sell_b:
            direction, gross, size = "buy Binance, sell Kraken", buy_b_sell_k, min(b.ask_size * b_ask, k.bid_size * k.bid)
        else:
            direction, gross, size = "buy Kraken, sell Binance", buy_k_sell_b, min(k.ask_size * k.ask, b.bid_size * b_bid)
        rows.append({"coin": coin, "direction": direction, "gross_gap_pct": 100 * gross,
                     "net_gap_pct": 100 * (gross - cost), "size_usd": size,
                     "binance_spread_pct": 100 * (b.ask / b.bid - 1), "kraken_spread_pct": 100 * (k.ask / k.bid - 1)})
    return rows
