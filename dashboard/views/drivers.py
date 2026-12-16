"""Page 4 - Driver Operations: driver status, supply by zone, repositioning moves."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import data as D
from dashboard import viz as V

st.title("Driver Operations")
st.caption("Synthetic fleet of 20,000 drivers (real driver positions are not published) moving through the real "
           "replayed requests. Recommendations: GET /drivers/{id}/recommendation — score = shortfall / (1 + travel min / 10).")

counts = D.driver_status_counts()
zs = D.zone_state(15)
names = D.zone_names()

# ------------------------------------------------------------------ status KPIs
free, enroute, ontrip, offline = (counts.get(s, 0) for s in ("available", "en_route", "on_trip", "offline"))
k = st.columns(5)
V.kpi(k[0], "Available", f"{free:,}")
V.kpi(k[1], "En route to pickup", f"{enroute:,}")
V.kpi(k[2], "On a trip", f"{ontrip:,}")
V.kpi(k[3], "Offline", f"{offline:,}")
V.kpi(k[4], "Utilisation", f"{(enroute + ontrip) / max(free + enroute + ontrip, 1):.0%}",
      help_="Share of working drivers that are busy (en route or on a trip)")

# ------------------------------------------------------------------ repositioning plan from the idlest zones
surplus_zones = zs.nsmallest(4, "gap")
moves = []
for _, row in surplus_zones.iterrows():
    sample = D.sample_free_drivers(int(row["zone_id"]), 1)
    if not sample:
        continue
    rec = D.api(f"/drivers/{sample[0]}/recommendation") or {}
    for rank, r in enumerate(rec.get("recommendations", []), start=1):
        moves.append({"from_zone": int(row["zone_id"]), "from_name": row["zone_name"], "idle_there": int(row["available_drivers"]),
                      "rank": rank, "to_zone": r["zone_id"], "to_name": r["zone_name"], "shortfall": r["shortfall"],
                      "travel_minutes": r["travel_minutes"], "score": r["score"]})
moves = pd.DataFrame(moves)

st.subheader("Supply map and repositioning plan")
layer = st.radio("Layer", ["Shortfall vs forecast", "Free drivers"], horizontal=True, label_visibility="collapsed")
geo = D.zones()[["zone_id", "rings"]].merge(zs, on="zone_id")
geo["gap_txt"] = geo["gap"].map(lambda v: "-" if pd.isna(v) else (f"short by {v:,.0f}" if v > 0 else f"{-v:,.0f} spare"))
geo["fc_txt"] = geo["forecast_requests"].map(lambda v: "-" if pd.isna(v) else f"{v:,.1f}")
if layer == "Free drivers":
    colors, vmax = V.sequential(geo["available_drivers"], V.SEQ_ORANGE)
    legend = ("Free drivers in the zone", V.SEQ_ORANGE, "0", f"{vmax:,.0f}+", None)
else:
    colors = V.diverging(geo["balance"].fillna(0))
    legend = ("Free drivers vs 15-min forecast", V.DIVERGING, "spare drivers", "short of drivers", "balanced")
z = D.zones().set_index("zone_id")
arcs = None
if len(moves):
    arcs = moves.assign(from_lon=moves["from_zone"].map(z["centroid_lon"]), from_lat=moves["from_zone"].map(z["centroid_lat"]),
                        to_lon=moves["to_zone"].map(z["centroid_lon"]), to_lat=moves["to_zone"].map(z["centroid_lat"]),
                        width=moves["rank"].map({1: 5, 2: 3, 3: 2}))
tooltip = ("<b>{zone_name}</b> <span style='color:#9c9c9c'>· {borough}</span><br/>"
           "Free drivers: <b>{available_drivers}</b> · forecast {fc_txt}<br/>{gap_txt}")
m, side = st.columns([2.2, 1])
with m:
    st.pydeck_chart(V.zone_map(geo, colors, tooltip, arcs=arcs, highlight=list(surplus_zones["zone_id"])))
    V.legend_gradient(*legend)
    st.caption("Arcs: suggested moves for an idle driver in each of the 4 zones with the most spare drivers "
               "(white end = from, aqua end = to; thicker = better ranked).")
with side:
    st.markdown("**Suggested moves**")
    if len(moves):
        st.dataframe(moves[["from_name", "rank", "to_name", "travel_minutes", "shortfall"]], hide_index=True, width="stretch",
                     column_config={"from_name": "From", "rank": "#", "to_name": "To",
                                    "travel_minutes": st.column_config.NumberColumn("Drive (min)", format="%.0f"),
                                    "shortfall": st.column_config.NumberColumn("Short by", format="%.0f")})
    else:
        st.info("No idle drivers to move right now.")

# ------------------------------------------------------------------ zone supply bars
st.subheader("Where the free drivers are")
top_free = zs.nlargest(12, "available_drivers").sort_values("available_drivers")
fig = go.Figure()
fig.add_trace(go.Bar(y=top_free["zone_name"], x=top_free["available_drivers"], orientation="h", name="Free drivers",
                     marker_color=V.S2, hovertemplate="%{y}: %{x:,} free<extra></extra>"))
fig.add_trace(go.Bar(y=top_free["zone_name"], x=top_free["forecast_requests"], orientation="h", name="Forecast requests (15 min)",
                     marker_color=V.S1, hovertemplate="%{y}: %{x:,.0f} forecast<extra></extra>"))
V.style(fig, height=420, hover="y unified")
fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
fig.update_layout(margin=dict(l=170, r=16))
st.plotly_chart(fig, width="stretch", theme=None)

# ------------------------------------------------------------------ single driver lookup
st.subheader("Driver lookup")
c = st.columns([2, 2, 3])
start_zone = c[0].selectbox("Zone", sorted(names), index=sorted(names).index(int(surplus_zones["zone_id"].iloc[0])),
                            format_func=D.zone_label)
pool = D.sample_free_drivers(start_zone, 20)
driver = c[1].selectbox("Available driver", pool) if pool else c[1].text_input("Driver id", "D00001")
rec = D.api(f"/drivers/{driver}/recommendation") if driver else None
with c[2]:
    if not rec:
        st.warning("Driver not found.")
    elif not rec.get("recommendations"):
        st.info(rec.get("note") or "No recommendation.")
    else:
        best = rec["recommendations"][0]
        st.success(f"**{driver}** in {rec['zone_name']}: drive **{best['travel_minutes']:.0f} min** to "
                   f"**{best['zone_name']}** — {best['shortfall']:.0f} more requests forecast than free drivers.")
        st.dataframe(pd.DataFrame(rec["recommendations"])[["zone_name", "score", "travel_minutes", "forecast_requests", "free_drivers"]],
                     hide_index=True, width="stretch")
