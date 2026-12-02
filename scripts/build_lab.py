"""Build the Regime Lab end to end on TRAIN + VALIDATION data only (test is held back for step 3).

    python scripts/build_lab.py

1. features per coin -> 2. scaler + HMM fitted on the training window -> 3. causal regime posteriors
4. playbook track records on the training window -> 5. paper-trade every variant on validation
Writes runs/latest/ (read by the dashboard). SIMULATED RESULTS - PAPER TRADING.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from regime_lab import config as C
from regime_lab import backtest, estimates, hmm
from regime_lab.features import Scaler, compute_features, resample
from regime_lab.strategy import set_family, signals

DATA = Path(os.environ.get("REGIME_LAB_DATA", C.DATA_DIR)) / "binance"


def main(bar: int, family: str, window: str = "validation"):
    t0 = time.time()
    C.BAR_MINUTES = bar
    set_family(family)
    OUT = C.ROOT / "runs" / (f"{bar}m_{family}" + ("_TEST" if window == "test" else ""))
    data_end = C.TEST_END if window == "test" else C.VAL_END
    run_start, run_end = (C.VAL_END, C.TEST_END) if window == "test" else (C.TRAIN_END, C.VAL_END)
    variants = [v for v in backtest.VARIANTS if v.name in ("long_only_1x", "long_short_1x")] if window == "test" \
        else backtest.VARIANTS
    OUT.mkdir(parents=True, exist_ok=True)
    feats, Xs = {}, {}
    for coin in C.UNIVERSE:
        df = pd.read_parquet(DATA / f"{coin}USDT_15m.parquet")
        df = df[(df.timestamp >= C.TRAIN_START) & (df.timestamp < data_end)].reset_index(drop=True)        # test data only loaded with --window test
        df = resample(df, bar)
        f = compute_features(df)
        train = f[f.timestamp < C.TRAIN_END]
        sc = Scaler(C.HMM_FEATURES).fit(train)
        feats[coin], Xs[coin] = f, sc.transform(f)
    print(f"features done {time.time()-t0:.0f}s")

    train_seqs = [Xs[c][(feats[c].timestamp < C.TRAIN_END).to_numpy()] for c in C.UNIVERSE]
    model, reasons, ll = hmm.fit(train_seqs)
    (OUT / "model.json").write_text(json.dumps({**model.to_dict(), "train_loglik": ll,
                                                "train_window": [str(C.TRAIN_START), str(C.TRAIN_END)],
                                                "state_reasons": reasons}, indent=2))
    print("\n".join(reasons))
    print(f"hmm done {time.time()-t0:.0f}s")

    data, stats = {}, []
    for coin in C.UNIVERSE:
        f = feats[coin]
        post = model.filter_frame(Xs[coin], f.timestamp)
        sig = signals(f, family)
        data[coin] = {"f": f, "post": post, "sig": sig}
        post.to_parquet(OUT / f"posterior_{coin}.parquet", index=False)
        g = estimates.gated_regime(post)
        tr = (f.timestamp < C.TRAIN_END).to_numpy()
        fwd = np.log(f.close.shift(-max(1, 240 // bar)) / f.close)   # next 4h return, for describing regimes only
        for r in C.REGIME_NAMES + ["UNCLEAR"]:
            m = (g == r).to_numpy() & tr
            stats.append({"coin": coin, "regime": r, "share_of_bars": m.mean(),
                          "avg_next_4h_return_pct": 100 * fwd[m].mean() if m.any() else np.nan,
                          "avg_vol_16": np.exp(f.log_vol_16[m]).mean() if m.any() else np.nan})
    st = pd.DataFrame(stats)
    st.to_csv(OUT / "regime_stats_by_coin.csv", index=False)
    st.groupby("regime")[["share_of_bars", "avg_next_4h_return_pct", "avg_vol_16"]].mean().to_csv(OUT / "regime_stats.csv")
    print(st.groupby("regime")[["share_of_bars", "avg_next_4h_return_pct"]].mean())
    print(f"posteriors done {time.time()-t0:.0f}s")

    ts = pd.to_datetime(data[C.UNIVERSE[0]]["f"].timestamp)
    tr_end = int((ts < C.TRAIN_END).sum())
    est = {}
    for label, funding, fee in (("spot", 0.0, C.FEE_RATE), ("perps", C.FUNDING_PER_8H, C.PERP_FEE_RATE)):
        rows = []
        for coin in C.UNIVERSE:
            d = data[coin]
            rows += estimates.track_record(coin, d["f"], d["post"], d["sig"], 200, tr_end, funding, fee)
        tr_trades = pd.DataFrame(rows)
        est[label] = estimates.summarise(tr_trades)
        est[label].to_csv(OUT / f"estimates_{label}.csv", index=False)
    print(f"estimates done {time.time()-t0:.0f}s")

    results = {}
    for v in variants:
        e = est["perps" if v.uses_perps else "spot"]
        trades, decisions, eq, risk = backtest.run(v, data, e, run_start, run_end, model.version)
        d = OUT / v.name
        d.mkdir(exist_ok=True)
        trades.to_csv(d / "trades.csv", index=False)
        decisions.to_csv(d / "decisions.csv", index=False)
        eq.to_csv(d / "equity.csv", index=False)
        results[v.name] = backtest.summary(trades, eq, decisions)
        print(v.name, results[v.name])

    # baselines over the same validation window
    val = (ts >= run_start) & (ts < run_end)
    bh = {}
    for coin in C.UNIVERSE:
        c = data[coin]["f"].close[val.to_numpy()]
        bh[coin] = c.iloc[-1] / c.iloc[0] - 1
    btc = data["BTC"]["f"].close[val.to_numpy()]
    results["baseline_buy_hold_btc"] = {"return_pct": round(100 * bh["BTC"], 2),
                                        "max_drawdown_pct": round(100 * float((btc / btc.cummax() - 1).min()), 2)}
    results["baseline_buy_hold_equal_weight"] = {"return_pct": round(100 * float(np.mean(list(bh.values()))), 2)}
    results["validation_window"] = [str(run_start), str(run_end)]
    results["window"] = window
    results["config"] = {"bar_minutes": bar, "family": family}
    (OUT / "summary.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"all done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bar", type=int, default=15, choices=[15, 60, 240], help="bar size in minutes")
    ap.add_argument("--family", default="guide", choices=["guide", "ride"], help="playbook family")
    ap.add_argument("--window", default="validation", choices=["validation", "test"],
                    help="test = the held-out Jun-Dec 2026 data; run once per frozen strategy")
    a = ap.parse_args()
    main(a.bar, a.family, a.window)
