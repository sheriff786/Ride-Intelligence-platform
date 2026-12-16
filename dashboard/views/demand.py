"""Page 2 - Demand Intelligence: zone heatmaps and forecasts (15 and 60 minutes ahead)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import data as D
from dashboard import viz as V

st.title("Demand Intelligence")
st.caption("Requests per zone per 15-min slot, forecast by the champion LightGBM models "
           "(15 min ahead: demand_h1, 60 min ahead: demand_h4). Trained on Jan–Mar 2025 TLC trips.")

names = D.zone_names()
zs15 = D.zone_state(15)
busiest = int(zs15.sort_values("forecast_requests", ascending=False)["zone_id"].iloc[0])

c = st.columns([1.2, 2.5, 1.2])
horizon = c[0].radio("Forecast horizon", [15, 60], format_func=lambda h: f"{h} minutes", horizontal=True)
zone = c[1].selectbox("Zone", sorted(names), index=sorted(names).index(busiest), format_func=D.zone_label)
hours = c[2].select_slider("History", [6, 12, 24, 48], value=24, format_func=lambda h: f"{h} h")

zs = zs15 if horizon == 15 else D.zone_state(horizon)
hdr = zs.attrs.get("forecast_header", {})
target_slot = D.last_complete_slot() + horizon * 60
last_week = D.demand_at(target_slot - 7 * 86400)
zs = zs.assign(last_week=zs["zone_id"].map(last_week).fillna(0))
zs["vs_week"] = (zs["forecast_requests"] - zs["last_week"]) / (zs["forecast_requests"] + zs["last_week"] + 1)

# ------------------------------------------------------------------ map
st.subheader(f"Zone heatmap · slot {D.local_str(target_slot, '%a %H:%M')}")
layer = st.radio("Layer", ["Forecast demand", "Change vs same time last week"], horizontal=True,
                 label_visibility="collapsed")
geo = D.zones()[["zone_id", "rings"]].merge(zs, on="zone_id")
geo["fc_txt"] = geo["forecast_requests"].map(lambda v: "-" if pd.isna(v) else f"{v:,.1f}")
geo["wk_txt"] = geo["last_week"].map(lambda v: f"{v:,.0f}")
if layer == "Forecast demand":
    colors, vmax = V.sequential(geo["forecast_requests"].fillna(0), V.SEQ_BLUE)
    legend = (f"Forecast requests in the slot ({horizon} min ahead)", V.SEQ_BLUE, "0", f"{vmax:,.0f}+", None)
else:
    colors = V.diverging(geo["vs_week"].fillna(0).clip(-0.6, 0.6), limit=0.6)
    legend = ("Forecast vs same slot last week", V.DIVERGING, "quieter than last week", "busier than last week", "same")
tooltip = ("<b>{zone_name}</b> <span style='color:#9c9c9c'>· {borough} · zone {zone_id}</span><br/>"
           f"Forecast ({horizon} min ahead): <b>{{fc_txt}}</b><br/>Same slot last week: {{wk_txt}}<br/>"
           "Requests last 15 min: {requests_prev_slot}")
m, side = st.columns([2.2, 1])
with m:
    st.pydeck_chart(V.zone_map(geo, colors, tooltip, highlight=[zone]))
    V.legend_gradient(*legend)
with side:
    st.markdown("**Forecast by borough**")
    b = zs.groupby("borough", as_index=False)["forecast_requests"].sum().sort_values("forecast_requests")
    b = b[b["borough"].isin(["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island", "EWR"])]
    fig = go.Figure(go.Bar(x=b["forecast_requests"], y=b["borough"], orientation="h", marker_color=V.S1,
                           text=[f"{v:,.0f}" for v in b["forecast_requests"]], textposition="outside",
                           textfont=dict(color=V.INK_2), hovertemplate="%{y}: %{x:,.0f}<extra></extra>"))
    V.style(fig, height=250, legend=False, hover="closest")
    fig.update_xaxes(visible=False, range=[0, float(b["forecast_requests"].max()) * 1.25])
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    fig.update_layout(margin=dict(l=100, r=8))
    st.plotly_chart(fig, width="stretch", theme=None)
    V.kpi(st, "City total, forecast", f"{hdr.get('total_forecast_requests', 0):,.0f}",
          f"{hdr.get('total_forecast_requests', 0) - sum(last_week.values()):+,.0f} vs last week")

# ------------------------------------------------------------------ zone drill-down
st.subheader(f"Zone drill-down · {D.zone_label(zone)}")
f15 = D.api(f"/forecast/{zone}?horizon=15") or {}
f60 = D.api(f"/forecast/{zone}?horizon=60") or {}
k = st.columns(4)
V.kpi(k[0], "Forecast, next 15 min", f"{f15.get('forecast_requests', 0):,.1f}")
V.kpi(k[1], "Forecast, 60 min ahead", f"{f60.get('forecast_requests', 0):,.1f}")
V.kpi(k[2], "Requests, last 15 min", f"{f15.get('last_slot_requests', 0):,}")
V.kpi(k[3], "Typical for this weekday & slot", f"{f15.get('typical_for_slot', 0):,.1f}",
      help_="Training-period mean for this zone, weekday and time of day (zone_dow_slot_mean_train)")

hist = D.demand_series((zone,), hours=hours)
fig = go.Figure()
V.line(fig, hist["local"], hist["last_week"], "Same time last week", V.S2)
V.line(fig, hist["local"], hist["requests"], "Requests (actual)", V.S1)
pts = [(pd.Timestamp(b["target_slot_local"]), b["forecast_requests"], f"{h}-min forecast")
       for h, b in ((15, f15), (60, f60)) if b.get("target_slot_local")]
if pts:
    fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], name="Forecast", mode="markers",
                             marker=dict(color=V.S3, size=10, line=dict(color=V.SURFACE, width=2)),
                             customdata=[p[2] for p in pts], hovertemplate="%{customdata}: %{y:,.1f}<extra></extra>"))
    for x, y, label in pts:
        V.end_label(fig, x, y, f"{label} {y:,.1f}")
V.style(fig, height=330, y_title="Requests per 15 min")
st.plotly_chart(fig, width="stretch", theme=None)

# ------------------------------------------------------------------ ranking
st.subheader(f"Top 20 zones · forecast {horizon} min ahead")
top = zs.nlargest(20, "forecast_requests")[["zone_id", "zone_name", "borough", "forecast_requests",
                                             "requests_prev_slot", "last_week"]].copy()
top["change_vs_last_week"] = (top["forecast_requests"] - top["last_week"]) / top["last_week"].where(top["last_week"] > 0)
st.dataframe(top, hide_index=True, width="stretch", column_config={
    "zone_id": "Zone", "zone_name": "Name", "borough": "Borough",
    "forecast_requests": st.column_config.ProgressColumn("Forecast", format="%.0f", min_value=0,
                                                         max_value=float(top["forecast_requests"].max())),
    "requests_prev_slot": st.column_config.NumberColumn("Last 15 min"),
    "last_week": st.column_config.NumberColumn("Same slot last week", format="%.0f"),
    "change_vs_last_week": st.column_config.NumberColumn("vs last week", format="percent")})
