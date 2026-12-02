import pandas as pd
import pytest

from regime_lab.data.quality import check
from regime_lab.data import kraken
from regime_lab.data.binance_history import months_between, _parse
from datetime import date
import io, zipfile


def candles(n=8, start="2026-01-01", gap_at=None, gap_len=0):
    ts = list(pd.date_range(start, periods=n + gap_len, freq="15min", tz="UTC"))
    if gap_at is not None:
        del ts[gap_at:gap_at + gap_len]
    df = pd.DataFrame({"timestamp": ts})
    df["open"] = 100.0
    df["high"] = 101.0
    df["low"] = 99.0
    df["close"] = 100.5
    df["volume"] = 5.0
    df["quote_volume"] = 500.0
    df["trades"] = 10
    return df


def test_clean_data_passes():
    r = check(candles())
    assert r.ok and r.missing_bars == 0 and r.gaps == []


def test_gap_is_counted():
    r = check(candles(n=8, gap_at=3, gap_len=4))
    assert r.missing_bars == 4
    assert len(r.gaps) == 1 and r.gaps[0][2] == 4
    assert r.ok  # gaps are reported, not failures


def test_duplicates_and_order_fail():
    df = candles()
    df = pd.concat([df, df.iloc[[2]]], ignore_index=True)
    r = check(df)
    assert r.duplicates == 1 and r.out_of_order >= 1 and not r.ok


def test_bad_ohlc_and_prices_fail():
    df = candles()
    df.loc[1, "high"] = 98.0      # high below low
    df.loc[2, "close"] = 0.0       # non-positive price
    r = check(df)
    assert r.bad_ohlc >= 1 and r.non_positive_price == 1 and not r.ok


def test_missing_column_raises():
    with pytest.raises(ValueError):
        check(candles().drop(columns=["close"]))


def test_kraken_merge_newer_wins_and_sorted():
    old = candles(n=4)
    new = candles(n=4, start="2026-01-01 00:30")
    new["close"] = 111.0
    m = kraken.merge(old, new)
    assert m["timestamp"].is_monotonic_increasing and not m["timestamp"].duplicated().any()
    assert len(m) == 6
    assert m.loc[m["timestamp"] == pd.Timestamp("2026-01-01 00:30", tz="UTC"), "close"].item() == 111.0


def test_months_between():
    assert months_between(date(2025, 11, 1), date(2026, 2, 3)) == [(2025, 11), (2025, 12), (2026, 1)]


@pytest.mark.parametrize("scale,unit", [(10**3, "ms"), (10**6, "us")])
def test_binance_parse_handles_ms_and_us(scale, unit):
    secs = int(pd.Timestamp("2025-03-01", tz="UTC").timestamp())
    row = f"{secs*scale},1,2,0.5,1.5,10,{(secs+899)*scale},15,7,5,7.5,0\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.csv", row)
    df = _parse(buf.getvalue())
    assert df["timestamp"].iloc[0] == pd.Timestamp("2025-03-01", tz="UTC")
    assert df["close"].iloc[0] == 1.5 and df["trades"].iloc[0] == 7
