import pytest

from regime_lab.arb.gaps import Quote, _match, gaps


def test_gap_directions_and_fees():
    b = {"BTC": Quote(100.0, 100.1, 2.0, 1.0)}          # USDT
    k = {"BTC": Quote(101.0, 101.2, 0.5, 0.5)}          # USD
    rows = gaps(b, k, usdt_usd=1.0, fee_binance=0.001, fee_kraken=0.004)
    r = [x for x in rows if x["coin"] == "BTC"][0]
    assert r["direction"] == "buy Binance, sell Kraken"
    assert r["gross_gap_pct"] == pytest.approx(100 * (101.0 / 100.1 - 1))
    assert r["net_gap_pct"] == pytest.approx(r["gross_gap_pct"] - 0.5)
    assert r["size_usd"] == pytest.approx(min(1.0 * 100.1, 0.5 * 101.0))


def test_usdt_conversion_changes_gap():
    b = {"ETH": Quote(1000.0, 1000.0, 1, 1)}
    k = {"ETH": Quote(1000.0, 1000.0, 1, 1)}
    r = gaps(b, k, usdt_usd=0.999, fee_binance=0, fee_kraken=0)[0]
    assert r["direction"] == "buy Binance, sell Kraken"
    assert r["gross_gap_pct"] == pytest.approx(100 * (1 / 0.999 - 1))


def test_kraken_legacy_keys():
    q = Quote(1, 2, 3, 4)
    assert _match({"XXBTZUSD": q}, "XBTUSD") is q
    assert _match({"USDTZUSD": q}, "USDTUSD") is q
    assert _match({"SOLUSD": q}, "SOLUSD") is q
