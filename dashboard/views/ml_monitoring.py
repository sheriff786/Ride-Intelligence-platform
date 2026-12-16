"""Page 5 - ML Monitoring: live model accuracy vs test, drift, API and stream performance, alerts."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import data as D
from dashboard import viz as V
from monitoring.exporter import error_ratio

# dark categorical slots in fixed order; a series keeps its slot (sorted names), never re-coloured by rank
SLOTS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]

st.title("ML Monitoring")
st.caption("Each demand forecast is logged when it is made (forecast:{model}:{slot} in Redis) and scored by "
           "monitoring/exporter.py once its slot has closed: live MAE on data the model has never seen.")

models = D.api("/models") or {}

# ------------------------------------------------------------------ live accuracy per demand model
st.subheader("Live accuracy vs held-out test")
cols = st.columns(2)
for col, (name, label) in zip(cols, (("demand_h1", "15 min ahead"), ("demand_h4", "60 min ahead"))):
    with col:
        info = models.get(name, {})
        test = info.get("test_mae")
        hist = D.accuracy_history(name)
        st.markdown(f"**{name}** · {label} · {info.get('algorithm', '?')} v{info.get('version', '?')}")
        if hist.empty or test is None:
            st.info("No scored slots yet: a forecast is scored ~25 min after it is made (slot end + 10-min watermark). "
                    "Keep the replay running.")
            continue
        avg = hist["mae"].tail(8).mean()
        recs = [(int(r.slot), {"mae": r.mae, "zones": r.zones, "actual_total": r.actual_total,
                               **({"abs_err": r.abs_err} if "abs_err" in hist and pd.notna(r.abs_err) else {})})
                for r in hist.tail(8).itertuples()]
        ratio = error_ratio(name, recs) or float("nan")
        state = "inactive" if ratio <= 1.1 else "pending" if ratio <= 1.2 else "firing"
        word = {"inactive": "as tested", "pending": "watch", "firing": "drift"}[state]
        k = st.columns(3)
        V.kpi(k[0], "Live MAE, last 8 slots", f"{avg:.2f}")
        V.kpi(k[1], "Live ÷ test error", f"{ratio:.2f}",
              help_="Live absolute error / the error the held-out test predicts for these hours of day "
                    "(test WAPE by hour x actual volume). Raw MAE grows with volume, so nights look better "
                    "and rush hours worse than the overall test MAE; this ratio removes that. Alert above 1.20.")
        V.kpi(k[2], "Slots scored", f"{len(hist)}")
        st.markdown(V.status_badge(state, word) + f" <span style='color:{V.INK_2}'>test MAE over all hours: {test:.2f}</span>",
                    unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["local"], y=hist["mae"], name="Live MAE per slot", mode="lines+markers",
                                 line=dict(color=V.S1, width=2), marker=dict(size=8, line=dict(color=V.SURFACE, width=2)),
                                 hovertemplate="%{y:.2f}<extra>live MAE</extra>"))
        fig.add_hline(y=test, line=dict(color=V.INK_2, width=1, dash="dash"))
        fig.add_annotation(x=hist["local"].iloc[0], y=test, text=f"test MAE {test:.2f}", showarrow=False, yshift=10,
                           xanchor="left", font=dict(color=V.INK_2, size=11))
        V.style(fig, height=260, y_title="MAE (requests / zone / slot)", legend=False)
        st.plotly_chart(fig, width="stretch", theme=None)

st.markdown("**City total per scored slot: forecast vs actual** (15-min model)")
h1 = D.accuracy_history("demand_h1")
if len(h1):
    fig = go.Figure()
    V.line(fig, h1["local"], h1["actual_total"], "Actual requests", V.S1)
    V.line(fig, h1["local"], h1["forecast_total"], "Forecast", V.S3)
    V.style(fig, height=260, y_title="Requests per 15 min")
    st.plotly_chart(fig, width="stretch", theme=None)
    err = (h1["forecast_total"] - h1["actual_total"]) / h1["actual_total"].where(h1["actual_total"] > 0)
    st.caption(f"City-wide error per slot: median {err.abs().median():.1%}, worst {err.abs().max():.1%}.")
else:
    st.caption("Appears after the first slots are scored.")

# ------------------------------------------------------------------ input drift
st.subheader("Input drift")
city = D.demand_series(None, hours=2)
if len(city) and city["last_week"].iloc[-1] > 0:
    now_v, wk_v = int(city["requests"].iloc[-1]), int(city["last_week"].iloc[-1])
    change = now_v / wk_v - 1
    k = st.columns(3)
    V.kpi(k[0], "City requests, last slot", f"{now_v:,}")
    V.kpi(k[1], "Same slot last week", f"{wk_v:,}")
    V.kpi(k[2], "Change vs last week", f"{change:+.1%}",
          help_="A large shift (holiday, storm, outage) means the inputs no longer look like training: "
                "expect live MAE to rise. Weekly pattern is the model's strongest signal (lag_672).")
else:
    st.caption("Needs a week of history in Redis (bootstrap: `make redis-bootstrap`).")

# ------------------------------------------------------------------ API + stream (Prometheus)
st.subheader("Serving and stream performance (Prometheus, last hour, wall-clock time)")
a, b = st.columns(2)
with a:
    st.markdown("**API requests / s by endpoint**")
    df = D.prom_range("sum by (endpoint) (rate(api_requests_total[2m]))", minutes=60)
    if df.empty:
        st.caption("No data yet.")
    else:
        fig = go.Figure()
        for i, s in enumerate(sorted(df["series"].unique())[:8]):
            d = df[df["series"] == s]
            V.line(fig, d["time"], d["value"], s, SLOTS[i], hover_fmt=".2f")
        V.style(fig, height=300, y_title="req/s")
        st.plotly_chart(fig, width="stretch", theme=None)
with b:
    st.markdown("**API latency** (all endpoints)")
    df = pd.concat([
        D.prom_range("histogram_quantile(0.5, sum by (le) (rate(api_request_seconds_bucket[5m]))) * 1000", 60).assign(series="p50"),
        D.prom_range("histogram_quantile(0.95, sum by (le) (rate(api_request_seconds_bucket[5m]))) * 1000", 60).assign(series="p95")])
    if df.empty:
        st.caption("No data yet.")
    else:
        fig = go.Figure()
        for s, color in (("p50", V.S1), ("p95", V.S2)):
            d = df[df["series"] == s]
            V.line(fig, d["time"], d["value"], s, color, hover_fmt=".0f")
        fig.add_hline(y=500, line=dict(color=V.CRITICAL, width=1, dash="dash"))
        fig.add_annotation(x=df["time"].min(), y=500, text="alert: p95 > 500 ms", showarrow=False, yshift=10,
                           xanchor="left", font=dict(color=V.INK_2, size=11))
        V.style(fig, height=300, y_title="ms")
        st.plotly_chart(fig, width="stretch", theme=None)

a, b = st.columns(2)
with a:
    st.markdown("**Stream events processed / s**")
    df = D.prom_range("rate(stream_events_total[2m])", minutes=60)
    if df.empty:
        st.caption("No data yet.")
    else:
        fig = go.Figure()
        for s, color, label in (("ride", V.S1, "ride requests"), ("driver", V.S2, "driver status"),
                                ("dead_letter", V.S3, "dead letter")):
            d = df[df["series"] == s]
            V.line(fig, d["time"], d["value"], label, color, hover_fmt=",.0f")
        V.style(fig, height=280, y_title="events/s")
        st.plotly_chart(fig, width="stretch", theme=None)
with b:
    st.markdown("**Alert rules** (Prometheus)")
    alerts = D.prom_alerts()
    if not alerts:
        st.caption("Prometheus not reachable.")
    for al in alerts:
        st.markdown(f"{V.status_badge(al['state'])} &nbsp; **{al['alert']}** "
                    f"<span style='color:{V.INK_2}'>· {al['severity']} · {al['summary']}</span>", unsafe_allow_html=True)

# ------------------------------------------------------------------ registry
st.subheader("Champion models loaded by the API")
if models:
    st.dataframe(pd.DataFrame([{**m, "train_window": str(m.get("train_window", {}).get("train", ""))} for m in models.values()]),
                 hide_index=True, width="stretch")
st.markdown("Model history and runs: [MLflow](http://localhost:5000) · Platform dashboard: [Grafana](http://localhost:3000)")
