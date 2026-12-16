"""Page 3 - ETA Analytics: trip-time predictions and how accurate they are."""
from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from dashboard import data as D
from dashboard import viz as V

st.title("ETA Analytics")
rep = D.ml_report("eta")
st.caption(f"Trip duration (pickup → drop-off) from the champion {rep.get('algorithm', 'XGBoost')} model "
           f"v{rep.get('registry', {}).get('version', '?')}, trained on Feb 2025 trips with zone-pair history from Jan.")

# ------------------------------------------------------------------ calculator
st.subheader("ETA calculator")
names = D.zone_names()
ids = sorted(names)
c = st.columns([2, 2, 1])
pu = c[0].selectbox("Pickup zone", ids, index=ids.index(132), format_func=D.zone_label)
do = c[1].selectbox("Drop-off zone", ids, index=ids.index(161), format_func=D.zone_label)
shared = c[2].toggle("Shared ride", value=False)
res = D.api_post("/eta", json.dumps({"pickup_zone_id": pu, "dropoff_zone_id": do, "shared_request": shared}))

z = D.zones().set_index("zone_id")
left, right = st.columns([1, 1.6])
with left:
    if not res or "error" in res:
        st.error(f"ETA request failed: {(res or {}).get('error', 'API not reachable')}")
    else:
        k = st.columns(2)
        V.kpi(k[0], "Predicted trip time", f"{res['eta_minutes']:.1f} min")
        hist = res.get("historical_mean_seconds")
        V.kpi(k[1], "Historical mean, this hour", "-" if hist is None else f"{hist / 60:.1f} min",
              help_="Mean duration of past trips between these zones at this hour (January history)")
        k = st.columns(2)
        V.kpi(k[0], "Straight-line distance", f"{res['straight_line_km']:.1f} km")
        V.kpi(k[1], "Past trips, this zone pair", f"{res['zone_pair_trips_in_history']:,}")
        st.caption(f"Request time {res['request_time_utc'][:16].replace('T', ' ')} UTC (the stream clock) · "
                   f"model {res['model']} v{res['version']}")
with right:
    geo = D.zones()[["zone_id", "zone_name", "borough", "rings"]].copy()
    geo["role"] = geo["zone_id"].map({pu: "pickup", do: "drop-off"}).fillna("")
    colors = [V._rgb(V.S1) if r == "pickup" else V._rgb(V.S3) if r == "drop-off" else [46, 46, 46] for r in geo["role"]]
    arcs = pd.DataFrame([{"from_lon": z.at[pu, "centroid_lon"], "from_lat": z.at[pu, "centroid_lat"],
                          "to_lon": z.at[do, "centroid_lon"], "to_lat": z.at[do, "centroid_lat"], "width": 4}])
    view = pdk.ViewState(latitude=(z.at[pu, "centroid_lat"] + z.at[do, "centroid_lat"]) / 2,
                         longitude=(z.at[pu, "centroid_lon"] + z.at[do, "centroid_lon"]) / 2, zoom=10, pitch=0)
    st.pydeck_chart(V.zone_map(geo, colors, "<b>{zone_name}</b> · {borough}<br/>{role}", highlight=[pu, do],
                               arcs=arcs, view=view, height=360))
    st.markdown(f'<span style="color:{V.S1}">■</span> pickup &nbsp; <span style="color:{V.S3}">■</span> drop-off',
                unsafe_allow_html=True)

# ------------------------------------------------------------------ accuracy on held-out trips
st.subheader("Accuracy on held-out test trips")
sample = D.eta_test_sample()
if sample.empty:
    st.info("Run `make eta-eval` to score a sample of test trips.")
    st.stop()
err = (sample["predicted_sec"] - sample["actual_sec"]) / 60
k = st.columns(4)
V.kpi(k[0], "Mean absolute error", f"{err.abs().mean():.1f} min",
      help_=f"{len(sample):,} random trips from the test window (16–31 Mar 2025), never used in training")
V.kpi(k[1], "Median absolute error", f"{err.abs().median():.1f} min")
V.kpi(k[2], "Within 5 minutes", f"{(err.abs() <= 5).mean():.0%}")
V.kpi(k[3], "Bias (predicted − actual)", f"{err.mean():+.1f} min", help_="Negative: the model tends to predict short")

a, b = st.columns(2)
with a:
    st.markdown("**Actual vs predicted trip time** (minutes, trips up to 60 min)")
    s = sample[(sample["actual_sec"] <= 3600) & (sample["predicted_sec"] <= 3600)]
    fig = go.Figure(go.Histogram2d(
        x=s["predicted_sec"] / 60, y=s["actual_sec"] / 60, xbins=dict(start=0, end=60, size=2),
        ybins=dict(start=0, end=60, size=2), colorscale=[[0, V.SURFACE]] + [[(i + 1) / len(V.SEQ_BLUE), c]
                                                                             for i, c in enumerate(V.SEQ_BLUE)],
        colorbar=dict(title=dict(text="trips", font=dict(color=V.INK_2)), tickfont=dict(color=V.INK_2), thickness=10),
        hovertemplate="predicted %{x} min<br>actual %{y} min<br>%{z} trips<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 60], y=[0, 60], mode="lines", line=dict(color=V.INK_2, width=1, dash="dash"),
                             hoverinfo="skip", showlegend=False))
    fig.add_annotation(x=52, y=55, text="perfect prediction", showarrow=False, font=dict(color=V.INK_2, size=11), textangle=-38)
    V.style(fig, height=380, x_title="Predicted (min)", y_title="Actual (min)", legend=False, hover="closest")
    st.plotly_chart(fig, width="stretch", theme=None)
with b:
    st.markdown("**Test MAE: model vs simple baselines** (minutes)")
    base = rep.get("baselines", {}).get("test") or rep.get("baselines", {}).get("val", {})
    rows = [("XGBoost model", rep["test"]["mae"] / 60, True)] + [
        (n.replace("_", " "), v["mae"] / 60, False) for n, v in base.items()]
    rows = sorted(rows, key=lambda r: r[1], reverse=True)
    fig = go.Figure(go.Bar(x=[r[1] for r in rows], y=[r[0] for r in rows], orientation="h",
                           marker_color=[V.S1 if r[2] else "#5a5a5a" for r in rows],
                           text=[f"{r[1]:.1f}" for r in rows], textposition="outside", textfont=dict(color=V.INK_2),
                           hovertemplate="%{y}: %{x:.2f} min<extra></extra>"))
    V.style(fig, height=380, legend=False, hover="closest")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    fig.update_layout(margin=dict(l=150, r=16))
    fig.update_xaxes(range=[0, max(r[1] for r in rows) * 1.18])
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption(f"The model is {rep.get('gain_vs_baseline_test', 0):.1%} better than the best baseline "
               f"({rep.get('best_baseline', '').replace('_', ' ')}).")

a, b, c = st.columns(3)
with a:
    st.markdown("**Error by hour of day** (WAPE, test)")
    h = pd.Series(rep.get("test_wape_by_hour", {})).rename(lambda x: int(x)).sort_index()
    fig = go.Figure(go.Bar(x=h.index, y=h.values, marker_color=V.S1, hovertemplate="%{x}:00 · %{y:.1%}<extra></extra>"))
    V.style(fig, height=280, legend=False, hover="closest")
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(dtick=3, title="Hour (NYC)")
    st.plotly_chart(fig, width="stretch", theme=None)
with b:
    st.markdown("**Error by trip length** (WAPE, test)")
    t = rep.get("test_wape_by_trip_length", {})
    order = [k for k in ("<10 min", "10-20 min", "20-40 min", "40+ min") if k in t]
    fig = go.Figure(go.Bar(x=order, y=[t[k] for k in order], marker_color=V.S1,
                           text=[f"{t[k]:.0%}" for k in order], textposition="outside", textfont=dict(color=V.INK_2),
                           hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
    V.style(fig, height=280, legend=False, hover="closest")
    fig.update_yaxes(tickformat=".0%", range=[0, max(t.values()) * 1.2])
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("Short trips are hardest in relative terms: a few minutes of pickup traffic is a large share.")
with c:
    st.markdown("**What drives the prediction** (feature importance)")
    imp = pd.Series(rep.get("importance", {})).sort_values().tail(8)
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=V.S1,
                           hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    V.style(fig, height=280, legend=False, hover="closest")
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch", theme=None)

with st.expander("Test trips sample (table)"):
    st.dataframe(sample.assign(actual_min=sample["actual_sec"] / 60, predicted_min=sample["predicted_sec"] / 60,
                               error_min=err)
                 [["request_local", "pickup_zone_id", "dropoff_zone_id", "trip_miles", "actual_min", "predicted_min", "error_min"]],
                 hide_index=True, width="stretch")
