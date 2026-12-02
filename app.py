"""Regime Lab dashboard.   streamlit run app.py
SIMULATED RESULTS - PAPER TRADING. Reads runs/latest/ written by scripts/build_lab.py."""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from regime_lab import config as C

RUNS = sorted(p for p in (C.ROOT / "runs").glob("*") if (p / "summary.json").exists()) if (C.ROOT / "runs").exists() else []
COLORS = {"TREND_UP": "#2ecc71", "TREND_DOWN": "#e74c3c", "CHOP": "#95a5a6", "SQUEEZE": "#f1c40f"}

st.set_page_config(page_title="Regime Lab", layout="wide")
st.markdown("<div style='background:#7b1f1f;color:white;padding:8px 14px;border-radius:6px;font-weight:700;"
            "text-align:center'>SIMULATED RESULTS — PAPER TRADING. Not investment advice. No real orders.</div>",
            unsafe_allow_html=True)

if not RUNS:
    st.error("No results yet. Run: python scripts/build_lab.py --bar 60 --family ride")
    st.stop()
RUN = C.ROOT / "runs" / st.sidebar.selectbox("Run (bar size + playbooks)", [p.name for p in RUNS])


@st.cache_data
def load(RUN):
    summary = json.loads((RUN / "summary.json").read_text())
    model = json.loads((RUN / "model.json").read_text())
    post = {c: pd.read_parquet(RUN / f"posterior_{c}.parquet") for c in C.UNIVERSE}
    return summary, model, post


summary, model, post = load(RUN)
variants = [k for k in summary if not k.startswith("baseline") and k not in ("validation_window", "config", "window")]

with st.sidebar:
    st.header("Controls")
    variant = st.selectbox("Variant", variants)
    st.caption(f"Regime threshold: **{C.POSTERIOR_THRESHOLD:.2f}** (classification confidence, not win probability)")
    st.caption(f"Account ${C.START_EQUITY:.0f} · risk {C.RISK_PER_TRADE:.0%}/trade · daily stop {C.DAILY_DRAWDOWN_STOP:.0%}")
    killed = C.KILL_SWITCH_FILE.exists()
    if st.button("RESUME" if killed else "KILL — stop all new entries", type="primary"):
        C.KILL_SWITCH_FILE.unlink() if killed else C.KILL_SWITCH_FILE.touch()
        st.rerun()
    st.write("Kill switch:", "**ON**" if killed else "off")

vdir = RUN / variant
trades = pd.read_csv(vdir / "trades.csv", parse_dates=["entry_time", "exit_time"]) if (vdir / "trades.csv").stat().st_size > 1 else pd.DataFrame()
decisions = pd.read_csv(vdir / "decisions.csv", parse_dates=["timestamp"])
equity = pd.read_csv(vdir / "equity.csv", parse_dates=["timestamp"])

tab_board, tab_perf, tab_trace, tab_model = st.tabs(["Regime board", "Performance", "Decision trace", "Model & estimates"])

with tab_board:
    times = equity.timestamp
    opts = list(times.iloc[::16]) + ([times.iloc[-1]] if (len(times) - 1) % 16 else [])
    when = st.select_slider("Bar (UTC)", options=opts, value=opts[-1],
                            format_func=lambda t: t.strftime("%Y-%m-%d %H:%M"))
    rows = []
    for c in C.UNIVERSE:
        p = post[c]
        r = p[pd.to_datetime(p.timestamp) <= when].iloc[-1]
        rows.append({"coin": c, **{k: r[k] for k in C.REGIME_NAMES}})
    board = pd.DataFrame(rows).set_index("coin")
    board["top"] = board[C.REGIME_NAMES].idxmax(axis=1)
    board["p"] = board[C.REGIME_NAMES].max(axis=1)
    clear, unclear = board[board.p >= C.POSTERIOR_THRESHOLD], board[board.p < C.POSTERIOR_THRESHOLD]
    fig = go.Figure()
    for k in C.REGIME_NAMES:
        fig.add_bar(y=board.index, x=board[k], name=k, orientation="h", marker_color=COLORS[k])
    fig.add_vline(x=C.POSTERIOR_THRESHOLD, line_dash="dash", line_color="white",
                  annotation_text="0.80 gate")
    fig.update_layout(barmode="group", template="plotly_dark", height=900, xaxis_range=[0, 1],
                      title="Four-regime posterior per asset (filtered, no look-ahead)")
    st.plotly_chart(fig, width='stretch')
    c1, c2 = st.columns(2)
    c1.subheader(f"Classified ({len(clear)})")
    c1.dataframe(clear[["top", "p"]].rename(columns={"top": "regime", "p": "posterior"}))
    c2.subheader(f"UNCLEAR ({len(unclear)})")
    c2.dataframe(unclear[["top", "p"]].rename(columns={"top": "best guess", "p": "posterior"}))
    st.subheader("Paper opportunities at this bar")
    near = decisions[(decisions.timestamp <= when) & (decisions.timestamp > when - pd.Timedelta("4h"))]
    st.dataframe(near.sort_values(["timestamp", "ev_R"], ascending=[False, False]) if len(near) else
                 pd.DataFrame({"info": ["no signals in the last 4 hours"]}), width='stretch')

with tab_perf:
    rows = [{"variant": k, **{m: v for m, v in s.items() if m != "skips"}} for k, s in summary.items()
            if k not in ("validation_window", "config", "window")]
    st.subheader(f"Validation window {summary['validation_window'][0][:10]} → {summary['validation_window'][1][:10]}")
    st.dataframe(pd.DataFrame(rows), width='stretch')
    fig = go.Figure()
    for v in variants:
        e = pd.read_csv(RUN / v / "equity.csv", parse_dates=["timestamp"])
        fig.add_scatter(x=e.timestamp, y=e.equity, name=v, line_width=3 if v == variant else 1)
    fig.update_layout(template="plotly_dark", title="Virtual equity ($)", height=450)
    st.plotly_chart(fig, width='stretch')
    st.subheader("Trades")
    st.dataframe(trades, width='stretch')
    st.download_button("Download trades CSV", trades.to_csv(index=False), f"{variant}_trades.csv")

with tab_trace:
    coin = st.selectbox("Asset", C.UNIVERSE)
    d = decisions[decisions.coin.isin([coin, "*"])].sort_values("timestamp", ascending=False)
    st.write(d.decision.value_counts())
    st.dataframe(d, width='stretch', height=600)
    st.download_button("Download decision log CSV", decisions.to_csv(index=False), f"{variant}_decisions.csv")

with tab_model:
    st.subheader("How hidden states were named")
    for r in model["state_reasons"]:
        st.code(r)
    st.caption(f"Trained on {model['train_window'][0][:10]} → {model['train_window'][1][:10]} only. "
               "Labels are modelling choices, not market truths.")
    st.dataframe(pd.read_csv(RUN / "regime_stats.csv"))
    est = pd.read_csv(RUN / f"estimates_{'perps' if ('short' in variant or '3x' in variant) else 'spot'}.csv")
    st.subheader("Playbook track record on the training window (R multiples)")
    st.caption("Kelly and half-Kelly are shown for education only. The bot never sizes from them: "
               "it risks at most 1% of equity per trade.")
    st.dataframe(est, width='stretch')
