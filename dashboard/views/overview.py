"""Page 1 - Overview: marketplace health at the stream's current moment."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import data as D
from dashboard import viz as V

st.title("Ride Intelligence — Operations Console")

zs = D.zone_state(15)
hdr = zs.attrs.get("forecast_header", {})
fc60 = D.api("/forecast?horizon=60&top=1") or {}
drivers = D.driver_status_counts()
if not D.stream_stats().get("last_event_ms"):
    st.info("No live data yet. Start the stream and the simulator (`make week3`), then refresh.")
    st.stop()

last_slot = D.last_complete_slot()
st.caption(f"NYC time {D.local_str(D.now_s())} · last complete 15-min slot {D.local_str(last_slot, '%H:%M')}–"
           f"{D.local_str(last_slot + D.SLOT_SEC, '%H:%M')} · demand model {hdr.get('model', '?')} v{hdr.get('version', '?')}")

# ------------------------------------------------------------------ KPIs
req_last = int(zs["requests_prev_slot"].sum())
series = D.demand_series(None, hours=1)
req_before = int(series["requests"].iloc[-2]) if len(series) > 1 else 0
free = int(zs["available_drivers"].sum())
busy = sum(v for k, v in drivers.items() if k in ("on_trip", "en_route"))
short_zones = int((zs["gap"] > 0).sum())
c = st.columns(6)
V.kpi(c[0], "Requests, last 15 min", f"{req_last:,}", f"{req_last - req_before:+,} vs slot before")
V.kpi(c[1], "Forecast 15 min", f"{hdr.get('total_forecast_requests', 0):,.0f}",
      help_="Sum of the 15-min demand model over all 263 zones")
V.kpi(c[2], "Available drivers", f"{free:,}")
V.kpi(c[3], "Busy drivers", f"{busy:,}")
V.kpi(c[4], "Demand ratio", f"{req_last / max(free, 1):.2f}",
      help_="Requests in the last 15 min per available driver. Above 1: not enough free drivers city-wide.")
V.kpi(c[5], "Zones short", f"{short_zones} / 263",
      help_="Zones short of drivers: the 15-min forecast is larger than the drivers free there now")

# ------------------------------------------------------------------ map
st.subheader("NYC demand and supply map")
ctrl = st.columns([3, 1])
layer = ctrl[0].radio("Layer", ["Supply vs demand balance", "Forecast demand (next 15 min)", "Free drivers"],
                      horizontal=True, label_visibility="collapsed")
three_d = ctrl[1].toggle("3D: height = forecast demand", value=False)

geo = D.zones()[["zone_id", "rings"]].merge(zs, on="zone_id")
geo["fc_txt"] = geo["forecast_requests"].map(lambda v: "-" if pd.isna(v) else f"{v:,.1f}")
geo["gap_txt"] = geo["gap"].map(lambda v: "-" if pd.isna(v) else (f"short by {v:,.0f}" if v > 0 else f"{-v:,.0f} spare"))
if layer.startswith("Supply"):
    colors = V.diverging(geo["balance"].fillna(0))
    legend = ("Free drivers vs forecast demand", V.DIVERGING, "more drivers than demand", "short of drivers", "balanced")
elif layer.startswith("Forecast"):
    colors, vmax = V.sequential(geo["forecast_requests"].fillna(0), V.SEQ_BLUE)
    legend = ("Forecast requests, next 15 min", V.SEQ_BLUE, "0", f"{vmax:,.0f}+", None)
else:
    colors, vmax = V.sequential(geo["available_drivers"], V.SEQ_ORANGE)
    legend = ("Free drivers in the zone", V.SEQ_ORANGE, "0", f"{vmax:,.0f}+", None)

tooltip = ("<b>{zone_name}</b> <span style='color:#9c9c9c'>· {borough} · zone {zone_id}</span><br/>"
           "Forecast next 15 min: <b>{fc_txt}</b><br/>Free drivers: <b>{available_drivers}</b> ({gap_txt})<br/>"
           "Requests last 15 min: {requests_prev_slot} · so far this slot: {requests_slot}")
left, right = st.columns([2.2, 1])
with left:
    st.pydeck_chart(V.zone_map(geo, colors, tooltip, height_col="forecast_requests" if three_d else None,
                               elevation_scale=60))
    V.legend_gradient(*legend)
with right:
    st.markdown("**Most short of drivers** (next 15 min)")
    top_short = zs.nlargest(8, "gap")[["zone_name", "forecast_requests", "available_drivers", "gap"]]
    st.dataframe(top_short.rename(columns={"zone_name": "Zone", "forecast_requests": "Forecast",
                                           "available_drivers": "Free", "gap": "Short by"}),
                 hide_index=True, width="stretch",
                 column_config={"Forecast": st.column_config.NumberColumn(format="%.0f"),
                                "Short by": st.column_config.NumberColumn(format="%.0f")})
    st.markdown("**Most idle drivers**")
    top_idle = zs.nsmallest(5, "gap").assign(spare=lambda d: -d["gap"])[["zone_name", "available_drivers", "forecast_requests", "spare"]]
    st.dataframe(top_idle.rename(columns={"zone_name": "Zone", "available_drivers": "Free",
                                          "forecast_requests": "Forecast", "spare": "Spare"}),
                 hide_index=True, width="stretch",
                 column_config={"Forecast": st.column_config.NumberColumn(format="%.0f"),
                                "Spare": st.column_config.NumberColumn(format="%.0f")})
    st.caption("Drivers stay where they drop off, so idle supply piles up at the airports while "
               "neighbourhoods run short. Driver Operations turns this into repositioning moves.")

# ------------------------------------------------------------------ city demand trend
st.subheader("City demand: last 24 hours")
city = D.demand_series(None, hours=24)
fig = go.Figure()
V.line(fig, city["local"], city["last_week"], "Same time last week", V.S2)
V.line(fig, city["local"], city["requests"], "Requests (actual)", V.S1)
pts = []
for h, body in ((15, hdr), (60, fc60)):
    if body.get("target_slot_local"):
        pts.append((pd.Timestamp(body["target_slot_local"]), body["total_forecast_requests"], f"{h}-min forecast"))
if pts:
    fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], name="Forecast", mode="markers",
                             marker=dict(color=V.S3, size=10, line=dict(color=V.SURFACE, width=2)),
                             customdata=[p[2] for p in pts],
                             hovertemplate="%{customdata}: %{y:,.0f}<extra></extra>"))
    for x, y, label in pts:
        V.end_label(fig, x, y, f"{label} {y:,.0f}")
V.style(fig, height=330, y_title="Requests per 15 min")
st.plotly_chart(fig, width="stretch", theme=None)

with st.expander("All 263 zones (table)"):
    st.dataframe(zs[["zone_id", "zone_name", "borough", "requests_prev_slot", "requests_slot", "forecast_requests",
                     "available_drivers", "gap"]].sort_values("gap", ascending=False),
                 hide_index=True, width="stretch")
