"""Tests for the Regime Lab: normalisation, forward filter, leakage, gate, costs, sizing, risk shutdown."""
import itertools

import numpy as np
import pandas as pd
import pytest

from regime_lab import config as C
from regime_lab.backtest import Variant, run
from regime_lab.estimates import gated_regime, kelly
from regime_lab.features import Scaler, compute_features
from regime_lab.hmm import RegimeModel, label_states
from regime_lab.risk import RiskManager
from regime_lab.strategy import PLAYBOOKS, TradePlan, check_exit, net_return, risk_fraction, signals


def toy_model():
    means = np.array([[2.0, 1.0, 0.0, 0.0], [-2.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5], [0.0, 0.0, -1.0, -1.0]])
    A = np.full((4, 4), 0.02) + np.eye(4) * 0.92
    return RegimeModel(np.full(4, 0.25), A, means, np.ones((4, 4)), ["TREND_UP", "TREND_DOWN", "CHOP", "SQUEEZE"])


def brute_force_posterior(m: RegimeModel, X: np.ndarray) -> np.ndarray:
    """P(state_T | o_1..o_T) by summing over every state path. Exponential, tiny inputs only."""
    K, T = 4, len(X)
    b = np.exp(m.log_emission(X))
    out = np.zeros(K)
    for path in itertools.product(range(K), repeat=T):
        p = m.startprob[path[0]] * b[0, path[0]]
        for t in range(1, T):
            p *= m.transmat[path[t - 1], path[t]] * b[t, path[t]]
        out[path[-1]] += p
    return out / out.sum()


def candles(n=600, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, 0.003, n)
    close = 100 * np.exp(np.cumsum(r))
    open_ = np.r_[100, close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.002, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.002, n))
    ts = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low, "close": close,
                         "volume": 1.0, "quote_volume": 100.0, "trades": 1})


# ---------------------------------------------------------------- forward filter
def test_posteriors_are_normalised():
    X = np.random.default_rng(1).normal(size=(300, 4))
    p = toy_model().filter(X)
    assert np.allclose(p.sum(axis=1), 1.0) and (p >= 0).all()


def test_forward_filter_matches_brute_force():
    m = toy_model()
    X = np.random.default_rng(2).normal(size=(6, 4))
    p = m.filter(X)
    for T in range(1, 7):
        assert np.allclose(p[T - 1], brute_force_posterior(m, X[:T]), atol=1e-10)


def test_filter_is_stable_with_extreme_observations():
    X = np.random.default_rng(3).normal(size=(50, 4)) * 1e3     # would underflow without scaling
    p = toy_model().filter(X)
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1.0)


def test_missing_observation_falls_back_to_prior():
    m = toy_model()
    X = np.random.default_rng(4).normal(size=(10, 4))
    X[5] = np.nan
    p = m.filter(X)
    assert np.allclose(p[5], p[4] @ m.transmat)


def test_no_future_leakage_in_filter():
    m = toy_model()
    X = np.random.default_rng(5).normal(size=(200, 4))
    a = m.filter(X)
    X2 = X.copy()
    X2[150:] = 99.0                     # change the future only
    b = m.filter(X2)
    assert np.allclose(a[:150], b[:150])


def test_no_future_leakage_in_features():
    df = candles(800)
    a = compute_features(df)
    df2 = df.copy()
    df2.loc[600:, ["open", "high", "low", "close"]] *= 3
    b = compute_features(df2)
    cols = C.HMM_FEATURES + ["ema20", "ema96", "atr14", "sma48", "std48", "hh48", "ll48"]
    pd.testing.assert_frame_equal(a.loc[:599, cols], b.loc[:599, cols])


def test_scaler_uses_training_rows_only():
    f = pd.DataFrame({"x": np.r_[np.zeros(50), np.ones(50)], "y": np.r_[np.ones(50), np.full(50, 1e6)]})
    sc = Scaler(["x"]).fit(f.iloc[:50].assign(x=np.r_[np.zeros(25), np.full(25, 2.0)]))
    assert sc.mean["x"] == pytest.approx(1.0)


def test_state_labels_follow_feature_means():
    labels, reasons = label_states(toy_model().means)
    assert labels == ["TREND_UP", "TREND_DOWN", "CHOP", "SQUEEZE"] and len(reasons) == 4


# ---------------------------------------------------------------- gate
def test_threshold_veto():
    post = pd.DataFrame({"TREND_UP": [0.79, 0.80, 0.10], "TREND_DOWN": [0.21, 0.20, 0.05],
                         "CHOP": [0, 0, 0.05], "SQUEEZE": [0, 0, 0.80]})
    assert list(gated_regime(post)) == ["UNCLEAR", "TREND_UP", "SQUEEZE"]


# ---------------------------------------------------------------- costs and exits
def test_cost_deductions():
    plan = TradePlan(1, 0, 100.0, 98.0, 103.0, 48)
    r = net_return(plan, 101.0, bars_held=32, fee=0.001, funding_per_8h=0.0001)
    assert r == pytest.approx(0.01 - 0.002 - 0.0001)
    assert risk_fraction(plan, fee=0.001, slip=0.0005) == pytest.approx(0.02 + 0.002 + 0.0005)


def test_stop_wins_ties_and_gaps_fill_at_open():
    plan = TradePlan(1, 0, 100.0, 98.0, 103.0, 48)
    price, why = check_exit(plan, 1, 99.0, 104.0, 97.0, 100.0, slip=0)
    assert why == "stop" and price == 98.0
    price, why = check_exit(plan, 2, 95.0, 96.0, 94.0, 95.0, slip=0)
    assert why == "gap_stop" and price == 95.0
    short = TradePlan(-1, 0, 100.0, 102.0, 97.0, 48)
    assert check_exit(short, 1, 100.0, 103.0, 96.0, 100.0, slip=0)[1] == "stop"


def test_time_exit():
    plan = TradePlan(1, 10, 100.0, 90.0, 110.0, 4)
    assert check_exit(plan, 12, 100, 101, 99, 100, slip=0) is None
    assert check_exit(plan, 13, 100, 101, 99, 100.5, slip=0) == (100.5, "time")


# ---------------------------------------------------------------- sizing and risk
def test_sizing_caps_loss_at_one_percent_and_leverage():
    rm = RiskManager(max_leverage=1.0)
    plan = TradePlan(1, 0, 100.0, 95.0, 110.0, 48)
    notional, loss = rm.size(plan, 250.0)
    assert loss <= 2.5 + 1e-9 and notional <= 250.0
    tight = TradePlan(1, 0, 100.0, 99.9, 101.0, 48)
    n1, l1 = RiskManager(max_leverage=1.0).size(tight, 250.0)
    n3, l3 = RiskManager(max_leverage=3.0).size(tight, 250.0)
    assert n1 == pytest.approx(250.0) and n3 == pytest.approx(2.5 / risk_fraction(tight)) and n3 <= 750.0 and l3 <= 2.5 + 1e-9


def test_liquidation_price():
    rm = RiskManager(max_leverage=3.0)
    long = TradePlan(1, 0, 100.0, 95.0, 110.0, 48)
    assert rm.liquidation_price(long) == pytest.approx(100 * (1 - 1 / 3 + C.MAINTENANCE_MARGIN))
    assert RiskManager(max_leverage=1.0).liquidation_price(long) is None


def test_daily_drawdown_shutdown_and_reset(tmp_path):
    rm = RiskManager(kill_file=tmp_path / "KILL")
    t = pd.Timestamp("2026-01-01 00:00", tz="UTC")
    assert rm.on_bar(t, 250.0) is False
    assert rm.on_bar(t + pd.Timedelta("1h"), 242.0) is True        
    assert rm.can_enter(0) == (False, "DAILY_DRAWDOWN_SHUTDOWN")
    rm.on_bar(t + pd.Timedelta("1D"), 242.0)
    assert rm.can_enter(0) == (True, "")


def test_kill_switch_and_position_limit(tmp_path):
    rm = RiskManager(kill_file=tmp_path / "KILL")
    assert rm.can_enter(1) == (False, "POSITION_LIMIT")
    (tmp_path / "KILL").touch()
    assert rm.can_enter(0) == (False, "KILL_SWITCH")


# ---------------------------------------------------------------- end-to-end simulator
def _toy_data(n=900):
    data = {}
    for k, coin in enumerate(["AAA", "BBB"]):
        f = compute_features(candles(n, seed=k, drift=0.0004))
        post = pd.DataFrame({"timestamp": f.timestamp, "TREND_UP": 0.9, "TREND_DOWN": 0.03, "CHOP": 0.04, "SQUEEZE": 0.03})
        data[coin] = {"f": f, "post": post, "sig": signals(f)}
    return data


def _est(ev):
    return pd.DataFrame([{"coin": c, "regime": "TREND_UP", "side": 1, "n": 100, "ev_R": ev, "status": "POSITIVE_EV" if ev > 0 else "NEGATIVE_EV"}
                         for c in ["AAA", "BBB"]])


def test_simulator_one_position_and_logs(tmp_path):
    data = _toy_data()
    ts = data["AAA"]["f"].timestamp
    trades, dec, eq, _ = run(Variant("t", False, 1.0), data, _est(0.2), ts.iloc[200], ts.iloc[-1], "test",
                             RiskManager(kill_file=tmp_path / "K"))
    assert len(trades) > 0
    t = trades.sort_values("entry_time")
    assert (t.entry_time.iloc[1:].values > t.exit_time.iloc[:-1].values).all()   # never two positions at once
    assert (t.notional <= t.equity_after - t.pnl + 1e-6).all()                    # no leverage at 1x
    assert (t.planned_loss <= 0.01 * (t.equity_after - t.pnl) + 1e-6).all()
    assert eq.equity.iloc[-1] == pytest.approx(C.START_EQUITY + trades.pnl.sum())
    assert {"ENTER"} <= set(dec.decision)


def test_simulator_skips_negative_ev(tmp_path):
    data = _toy_data()
    ts = data["AAA"]["f"].timestamp
    trades, dec, _, _ = run(Variant("t", False, 1.0), data, _est(-0.1), ts.iloc[200], ts.iloc[-1], "test",
                            RiskManager(kill_file=tmp_path / "K"))
    assert trades.empty and dec.reason.str.startswith("NEGATIVE_EV").all()


def test_kelly():
    assert kelly(0.64, 2.4) == pytest.approx(0.49, abs=1e-3)


def test_resample_hourly_ohlc():
    from regime_lab.features import resample
    df = candles(8)
    h = resample(df, 60)
    assert len(h) == 2
    assert h.open.iloc[0] == df.open.iloc[0] and h.close.iloc[0] == df.close.iloc[3]
    assert h.high.iloc[0] == df.high.iloc[:4].max() and h.low.iloc[1] == df.low.iloc[4:8].min()


def test_resample_drops_incomplete_bar():
    from regime_lab.features import resample
    assert len(resample(candles(6), 60)) == 1


def test_ride_exits_on_regime_change():
    plan = TradePlan(1, 0, 100.0, 95.0, float("inf"), 400, "TREND_UP")
    assert check_exit(plan, 3, 100, 101, 99, 100.5, slip=0, top_regime="TREND_UP") is None
    assert check_exit(plan, 4, 100, 101, 99, 100.5, slip=0, top_regime="CHOP") == (100.5, "regime_change")


def test_funding_scales_with_bar_size():
    plan = TradePlan(1, 0, 100.0, 95.0, 110.0, 48)
    old = C.BAR_MINUTES
    try:
        C.BAR_MINUTES = 60
        assert net_return(plan, 100.0, 8, fee=0, funding_per_8h=0.0001) == pytest.approx(-0.0001)
    finally:
        C.BAR_MINUTES = old
