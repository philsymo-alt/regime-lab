"""Rolling (walk-forward) test: retrain on the previous N months, test on the next M months, step M.

Every test window is unseen by the model and the playbook estimates used in it.
    python scripts/walk_forward.py --bar 60 --family ride
    python scripts/walk_forward.py --bar 60 --family filter      # regime model as a risk filter
Writes runs/walkforward_<bar>m_<family>/folds.csv and summary.json. SIMULATED RESULTS - PAPER TRADING.

Coins join a fold only if they have data from the start of its training window. Short exchange
outages (< 1 day) are filled with flat bars at the last price; coins with longer holes are left out.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from regime_lab import backtest, config as C, estimates, hmm
from regime_lab.features import Scaler, compute_features, resample
from regime_lab.strategy import set_family, signals

DATA = C.DATA_DIR / "binance"


def load_all(bar: int) -> dict:
    out = {}
    for coin in C.UNIVERSE:
        df = pd.read_parquet(DATA / f"{coin}USDT_15m.parquet")
        out[coin] = resample(df, bar).set_index("timestamp")
    return out


def fold_frame(raw: pd.DataFrame, idx: pd.DatetimeIndex, bar: int) -> pd.DataFrame | None:
    """Reindex to the fold timeline; fill short gaps with flat bars; None if the coin can't be used."""
    if raw.index[0] > idx[0]:
        return None
    d = raw.reindex(idx)
    missing = d.close.isna()
    if missing.any():
        run = missing.groupby((~missing).cumsum()).transform("sum")
        if run.max() * bar > 24 * 60:
            return None
        d["close"] = d.close.ffill()
        for k in ("open", "high", "low"):
            d[k] = d[k].fillna(d.close)
        d[["volume", "quote_volume", "trades"]] = d[["volume", "quote_volume", "trades"]].fillna(0)
    return d.reset_index().rename(columns={"index": "timestamp"})


def max_dd(eq: pd.Series) -> float:
    return float((eq / eq.cummax() - 1).min())


def risk_filter(data: dict, test_mask: np.ndarray, fee: float) -> dict:
    """Equal-weight basket; each coin is held only while its gated regime is not TREND_DOWN.
    Decision at bar close t applies to the return from t to t+1. Fee charged on every switch."""
    rets, pos = [], []
    for c, d in data.items():
        close = d["f"].close.to_numpy()
        r = np.r_[np.diff(close) / close[:-1], 0.0]               # return from t to t+1
        g = estimates.gated_regime(d["post"]).to_numpy()
        p = (g != "TREND_DOWN").astype(float)
        rets.append(r[test_mask])
        pos.append(p[test_mask])
    R, P = np.array(rets), np.array(pos)
    n = len(R)
    switches = np.abs(np.diff(np.c_[np.zeros(n), P], axis=1))
    filt = (P * R - switches * fee).mean(axis=0)
    hold = R.mean(axis=0)
    eq_f = C.START_EQUITY * np.cumprod(1 + filt)
    eq_h = C.START_EQUITY * np.cumprod(1 + hold)
    return {"filter_return_pct": 100 * (eq_f[-1] / C.START_EQUITY - 1), "filter_max_dd_pct": 100 * max_dd(pd.Series(eq_f)),
            "hold_return_pct": 100 * (eq_h[-1] / C.START_EQUITY - 1), "hold_max_dd_pct": 100 * max_dd(pd.Series(eq_h)),
            "time_invested_pct": 100 * P.mean()}


def main(bar: int, family: str, train_months: int, test_months: int, first_test: str):
    t0 = time.time()
    C.BAR_MINUTES = bar
    set_family("ride" if family == "filter" else family)
    out = C.ROOT / "runs" / f"walkforward_{bar}m_{family}"
    out.mkdir(parents=True, exist_ok=True)
    raw = load_all(bar)
    last = min(r.index[-1] for r in raw.values())
    rows = []
    test_start = pd.Timestamp(first_test, tz="UTC")
    while test_start + pd.DateOffset(months=test_months) <= last + pd.Timedelta(minutes=bar):
        train_start = test_start - pd.DateOffset(months=train_months)
        test_end = test_start + pd.DateOffset(months=test_months)
        idx = pd.date_range(train_start, test_end, freq=f"{bar}min", inclusive="left", tz="UTC")
        data, feats, Xs = {}, {}, {}
        for coin, r in raw.items():
            d = fold_frame(r, idx, bar)
            if d is None:
                continue
            f = compute_features(d)
            sc = Scaler(C.HMM_FEATURES).fit(f[f.timestamp < test_start])
            feats[coin], Xs[coin] = f, sc.transform(f)
        coins = list(feats)
        if len(coins) < 3:
            test_start = test_end
            continue
        tr_mask = (feats[coins[0]].timestamp < test_start).to_numpy()
        model, _, _ = hmm.fit([Xs[c][tr_mask] for c in coins])
        for c in coins:
            f = feats[c]
            data[c] = {"f": f, "post": model.filter_frame(Xs[c], f.timestamp),
                       "sig": signals(f, "ride" if family == "filter" else family)}
        n_tr = int(tr_mask.sum())
        row = {"test_start": str(test_start.date()), "test_end": str(test_end.date()), "coins": len(coins)}
        test_mask = ~tr_mask
        btc = data.get("BTC")
        if btc is not None:
            cl = btc["f"].close[test_mask]
            row["btc_hold_pct"] = 100 * (cl.iloc[-1] / cl.iloc[0] - 1)
        if family == "filter":
            row.update(risk_filter(data, test_mask, C.FEE_RATE))
        else:
            ests = {}
            for label, fund, fee in (("spot", 0.0, C.FEE_RATE), ("perps", C.FUNDING_PER_8H, C.PERP_FEE_RATE)):
                tr = []
                for c in coins:
                    d = data[c]
                    tr += estimates.track_record(c, d["f"], d["post"], d["sig"], 200, n_tr, fund, fee)
                ests[label] = estimates.summarise(pd.DataFrame(tr)) if tr else pd.DataFrame(
                    columns=["coin", "regime", "side", "n", "ev_R", "status"])
            hold = np.mean([data[c]["f"].close[test_mask].iloc[-1] / data[c]["f"].close[test_mask].iloc[0] - 1 for c in coins])
            row["equal_weight_hold_pct"] = 100 * hold
            for v in backtest.VARIANTS[:2]:
                trades, dec, eq, _ = backtest.run(v, data, ests["perps" if v.uses_perps else "spot"],
                                                   test_start, test_end, model.version)
                s = backtest.summary(trades, eq, dec)
                row[f"{v.name}_pct"] = s["return_pct"]
                row[f"{v.name}_dd_pct"] = s["max_drawdown_pct"]
                row[f"{v.name}_trades"] = s["trades"]
        rows.append(row)
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}, f"{time.time()-t0:.0f}s", flush=True)
        test_start = test_end
    folds = pd.DataFrame(rows)
    folds.to_csv(out / "folds.csv", index=False)
    summ = {"bar_minutes": bar, "family": family, "train_months": train_months, "test_months": test_months,
            "folds": len(folds)}
    for col in folds.columns:
        if col.endswith("_pct") and not col.endswith("dd_pct"):
            chained = float(np.prod(1 + folds[col] / 100) - 1)
            summ[col] = {"chained_return_pct": round(100 * chained, 1),
                         "folds_positive": int((folds[col] > 0).sum()),
                         "median_fold_pct": round(float(folds[col].median()), 2)}
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bar", type=int, default=60, choices=[15, 60, 240])
    ap.add_argument("--family", default="ride", choices=["guide", "ride", "filter"])
    ap.add_argument("--train-months", type=int, default=24)
    ap.add_argument("--test-months", type=int, default=3)
    ap.add_argument("--first-test", default="2022-01-01")
    a = ap.parse_args()
    main(a.bar, a.family, a.train_months, a.test_months, a.first_test)
