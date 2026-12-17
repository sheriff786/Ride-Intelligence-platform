"""Page 1 - Overview: the live geospatial console (design: claude.ai artifact "Ride Intelligence live
geospatial console design", modelled on the layout of NYC TLC's public Power BI report, made live).

    header      brand + LIVE pill (stream clock, refresh cadence)
    KPI row     requests last 15 min, forecast 15 min / 1 h, free drivers, zones short, live model error
    map         taxi-zone polygons, 4 layer buttons, click a zone -> detail card; callouts on the extremes
    right       city requests vs last week + forecast points, Top 3 short / Top 3 idle, repositioning card
    bottom      "where riders will wait" table
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import data as D
from dashboard import viz as V
from monitoring.exporter import error_ratio

V.chrome_css()
stats = D.stream_stats()
live = bool(stats.get("last_event_ms"))
refresh = st.session_state.get("refresh_s", 15) if st.session_state.get("auto_refresh") else None
V.header_bar("Ride Intelligence", "Live operations · NYC high-volume for-hire trips",
             D.local_str(D.now_s(), "%a %d %b %Y · %H:%M") if live else None, refresh)
if not live:
    st.info("No live data yet. Start the stream and the simulator (`make week3`), then refresh.")
    st.stop()

zs = D.zone_state(15)
zs = zs[zs["zone_id"] != 1].reset_index(drop=True)        # EWR (Newark) is outside the TLC service area
hdr = zs.attrs.get("forecast_header", {})
fc60 = D.api("/forecast?horizon=60&top=1") or {}
drivers = D.driver_status_counts()
last_slot = D.last_complete_slot()
st.caption(f"Last complete 15-min slot {D.local_str(last_slot, '%H:%M')}–{D.local_str(last_slot + D.SLOT_SEC, '%H:%M')} · "
           f"demand model {hdr.get('model', '?')} v{hdr.get('version', '?')} · map: {len(zs)} TLC taxi zones")

# ------------------------------------------------------------------ KPI row
req_last = int(zs["requests_prev_slot"].sum())
series = D.demand_series(None, hours=1)
req_before = int(series["requests"].iloc[-2]) if len(series) > 1 else 0
free = int(zs["available_drivers"].sum())
busy = sum(v for k, v in drivers.items() if k in ("on_trip", "en_route"))
short_zones = int((zs["gap"] > 0).sum())


def live_ratio(model: str) -> float | None:
    """Live error / the error the held-out test predicts for these hours (same as ML Monitoring)."""
    hist = D.accuracy_history(model).tail(8)
    if hist.empty:
        return None
    recs = [(int(r.slot), {"mae": r.mae, "zones": r.zones, "actual_total": r.actual_total,
                           **({"abs_err": r.abs_err} if pd.notna(r.abs_err) else {})}) for r in hist.itertuples()]
    return error_ratio(model, recs)


ratio = live_ratio("demand_h1")
c = st.columns(6)
V.kpi(c[0], "Requests, last 15 min", f"{req_last:,}", f"{req_last - req_before:+,} vs prior slot")
V.kpi(c[1], "Forecast 15 min", f"{hdr.get('total_forecast_requests', 0):,.0f}",
      help_="Sum of the 15-min demand model over all zones")
V.kpi(c[2], "Forecast 1 hour", f"{fc60.get('total_forecast_requests', 0):,.0f}",
      help_="60-min-ahead model: requests expected in the 15-min slot one hour from now")
V.kpi(c[3], "Free drivers", f"{free:,}", f"{busy:,} busy", arrow=False)
V.kpi(c[4], "Zones short", f"{short_zones}", f"of {len(zs)} zones", arrow=False,
      help_="Forecast for the next 15 min is larger than the drivers free in the zone now")
V.kpi(c[5], "Model error", "-" if ratio is None else f"{ratio:.2f}×",
      None if ratio is None else ("as tested" if ratio <= 1.1 else "watch" if ratio <= 1.2 else "drift"), arrow=False,
      help_="15-min model, last 8 scored slots: live error ÷ the error the held-out test predicts for these "
            "hours. 1.0 = as tested; the ModelDrift alert fires above 1.2.")

# ------------------------------------------------------------------ map + right column
LAYERS = {"Supply vs demand": "balance", "Forecast demand": "forecast", "Free drivers": "drivers",
          "Last 15 min": "requests"}
left, right = st.columns([2.15, 1], gap="large")
with left:
    st.subheader("Demand and supply by taxi zone")
    ctrl = st.columns([4, 1.3])
    picked = ctrl[0].segmented_control("Map layer", list(LAYERS), default="Supply vs demand",
                                       label_visibility="collapsed", key="ov_layer")
    layer = LAYERS[picked or "Supply vs demand"]
    three_d = ctrl[1].toggle("3D", value=False, help="Extrude zones by forecast demand")

    geo = D.zones()[["zone_id", "rings"]].merge(zs, on="zone_id")
    geo["fc_txt"] = geo["forecast_requests"].map(lambda v: "-" if pd.isna(v) else f"{v:,.1f}")
    geo["gap_txt"] = geo["gap"].map(lambda v: "-" if pd.isna(v) else (f"short by {v:,.0f}" if v > 0 else f"{-v:,.0f} spare"))
    if layer == "balance":
        colors = V.diverging(geo["balance"].fillna(0))
        legend = ("Free drivers vs forecast demand", V.DIVERGING, "more drivers than riders", "riders will wait", "balanced")
        idle = geo.nsmallest(2, "gap")
        callouts = [(r, f"{r.zone_name}: {r.available_drivers:,} idle") for r in idle.itertuples()]
        callouts += [(r, f"{r.zone_name}: short {r.gap:,.0f}") for r in geo.nlargest(1, "gap").itertuples()]
    else:
        col, ramp, unit, title = {
            "forecast": ("forecast_requests", V.SEQ_BLUE, "forecast", "Forecast requests, next 15 min"),
            "drivers": ("available_drivers", V.SEQ_ORANGE, "free", "Free drivers in the zone"),
            "requests": ("requests_prev_slot", V.SEQ_BLUE, "requests", "Requests in the last complete 15 min"),
        }[layer]
        colors, vmax = V.sequential(geo[col].fillna(0), ramp)
        legend = (title, ramp, "0", f"{vmax:,.0f}+", None)
        callouts = [(r, f"{r.zone_name}: {getattr(r, col):,.0f} {unit}") for r in geo.nlargest(2, col).itertuples()]
    labels = pd.DataFrame([{"lon": r.centroid_lon, "lat": r.centroid_lat, "text": t} for r, t in callouts])

    default_zone = int(zs.loc[zs["gap"].idxmax(), "zone_id"])            # the worst shortage
    sel = st.session_state.get("ov_zone", default_zone)
    tooltip = ("<b>{zone_name}</b> <span style='color:#9c9c9c'>· {borough} · zone {zone_id}</span><br/>"
               "Forecast next 15 min: <b>{fc_txt}</b><br/>Free drivers: <b>{available_drivers}</b> ({gap_txt})<br/>"
               "Requests last 15 min: {requests_prev_slot}<br/><span style='color:#9c9c9c'>click for details</span>")
    event = st.pydeck_chart(
        V.zone_map(geo, colors, tooltip, height_col="forecast_requests" if three_d else None, elevation_scale=60,
                   highlight=[sel], labels=labels, height=540),
        on_select="rerun", selection_mode="single-object", key="ov_map")
    objs = ((getattr(event, "selection", None) or {}).get("objects") or {}).get(V.ZONE_LAYER) or []
    if objs:
        props = objs[0].get("properties", objs[0])
        if props.get("zone_id") is not None and int(props["zone_id"]) != sel:
            st.session_state["ov_zone"] = int(props["zone_id"])
            st.rerun()
    V.legend_gradient(*legend)

    z = zs.set_index("zone_id").loc[sel]
    gap = z["gap"]
    V.zone_card(z["zone_name"], f"{z['borough']} · zone {sel}" + (" · airport" if z["is_airport"] else ""),
                [("Forecast next 15 min", "-" if pd.isna(z["forecast_requests"]) else f"{z['forecast_requests']:,.1f}"),
                 ("Free drivers now", f"{int(z['available_drivers']):,}"),
                 ("Requests last 15 min", f"{int(z['requests_prev_slot']):,}")],
                "No forecast for this zone" if pd.isna(gap) else
                (f"Short by {gap:,.0f} drivers: riders will wait" if gap > 0 else f"{-gap:,.0f} spare drivers"),
                short=bool(gap > 0))

with right:
    st.markdown("**City requests per 15 min**")
    city = D.demand_series(None, hours=12)
    fig = go.Figure()
    V.line(fig, city["local"], city["last_week"], "Same time last week", V.S2)
    V.line(fig, city["local"], city["requests"], "Actual", V.S1)
    pts = [(pd.Timestamp(b["target_slot_local"]), b["total_forecast_requests"], f"{h}-min forecast")
           for h, b in ((15, hdr), (60, fc60)) if b.get("target_slot_local")]
    if pts:
        fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], name="Forecast", mode="markers",
                                 marker=dict(color=V.S3, size=9, line=dict(color=V.SURFACE, width=2)),
                                 customdata=[p[2] for p in pts], hovertemplate="%{customdata}: %{y:,.0f}<extra></extra>"))
    V.style(fig, height=250)
    fig.update_layout(margin=dict(l=48, r=12, t=30, b=30))
    fig.update_xaxes(tickformat="%H:%M")
    st.plotly_chart(fig, width="stretch", theme=None)

    V.top_list("Top 3 short of drivers · next 15 min",
               [(r.zone_name, f"{r.borough} · {r.forecast_requests:,.0f} forecast, {r.available_drivers:,} free",
                 f"−{r.gap:,.0f}") for r in zs.nlargest(3, "gap").itertuples()])
    V.top_list("Top 3 idle supply",
               [(r.zone_name, f"{r.borough} · {r.forecast_requests:,.0f} forecast", f"{r.available_drivers:,}")
                for r in zs.nsmallest(3, "gap").itertuples()])

    shortfall = float(zs.loc[zs["gap"] > 0, "gap"].sum())
    surplus = float(-zs.loc[zs["gap"] < 0, "gap"].sum())
    with st.container(border=True):
        st.markdown("**Repositioning**")
        st.markdown(f"<span style='color:{V.INK_2};font-size:13px'>{short_zones} zones need "
                    f"<b style='color:{V.INK}'>{shortfall:,.0f}</b> more drivers in the next 15 min; "
                    f"<b style='color:{V.INK}'>{surplus:,.0f}</b> spare drivers wait elsewhere, mostly at the airports.</span>",
                    unsafe_allow_html=True)
        st.page_link("views/drivers.py", label="Plan driver moves", icon=":material/alt_route:")

# ------------------------------------------------------------------ where riders will wait
st.subheader("Where riders will wait")
wait = zs[zs["gap"] > 0].nlargest(8, "gap")[["zone_name", "borough", "forecast_requests", "available_drivers",
                                               "gap", "requests_prev_slot"]]
st.dataframe(wait.rename(columns={"zone_name": "Zone", "borough": "Borough", "forecast_requests": "Forecast 15 min",
                                  "available_drivers": "Free drivers", "gap": "Short by",
                                  "requests_prev_slot": "Requests last 15 min"}),
             hide_index=True, width="stretch",
             column_config={"Forecast 15 min": st.column_config.NumberColumn(format="%.0f"),
                            "Short by": st.column_config.ProgressColumn(format="%.0f", min_value=0,
                                                                        max_value=float(max(wait["gap"].max(), 1)),
                                                                        color=V.DIVERGING[-2])})

with st.expander(f"All {len(zs)} zones (table)"):
    st.dataframe(zs[["zone_id", "zone_name", "borough", "requests_prev_slot", "requests_slot", "forecast_requests",
                     "available_drivers", "gap"]].sort_values("gap", ascending=False),
                 hide_index=True, width="stretch")
st.caption("Sources: TLC HVFHV trip records (replayed as a live stream), TLC taxi-zone boundaries, "
           "Ride Intelligence demand models. Drivers are a simulated fleet.")
