"""Ride Intelligence - Operations Console (Week 5).

    streamlit run dashboard/app.py          (make dashboard)  ->  http://localhost:8501

Five pages over the running platform: Overview, Demand Intelligence, ETA Analytics,
Driver Operations, ML Monitoring. Maps draw the TLC taxi-zone polygons (silver/taxi_zones),
not centroids. Data: the Week 4 API, Redis (Week 3 stream), Prometheus (Week 5).
"""
from __future__ import annotations

import time

import streamlit as st

from dashboard import data as D
from dashboard import viz as V

REFRESH_S = 15
st.session_state["refresh_s"] = REFRESH_S

st.set_page_config(page_title="Ride Intelligence - Operations Console", page_icon=":material/local_taxi:",
                   layout="wide", initial_sidebar_state="expanded")

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("views/demand.py", title="Demand Intelligence", icon=":material/map:"),
    st.Page("views/eta.py", title="ETA Analytics", icon=":material/schedule:"),
    st.Page("views/drivers.py", title="Driver Operations", icon=":material/directions_car:"),
    st.Page("views/ml_monitoring.py", title="ML Monitoring", icon=":material/monitoring:"),
]
nav = st.navigation(pages, position="top")          # section tabs across the top, as in the design

# ------------------------------------------------------------------ sidebar: clock, health, links
with st.sidebar:
    st.markdown("### Ride Intelligence")
    stats = D.stream_stats()
    if stats.get("last_event_ms"):
        st.markdown(f"**Stream clock** (NYC)  \n{D.local_str(D.now_s())}")
        st.caption("Replay of real TLC requests: the console shows the moment the stream has reached.")
    else:
        st.warning("No stream data in Redis yet: run `make week3` or `make simulate`.")

    health = D.api("/health")
    checks = {"API": bool(health), "Redis": bool(health and health.get("redis")),
              "Prometheus": D.prom_value("up") is not None}
    st.markdown("  \n".join(V.health_badge(name, ok) for name, ok in checks.items()), unsafe_allow_html=True)

    st.divider()
    st.markdown("[Grafana](http://localhost:3000) · [Prometheus](http://localhost:9090) · "
                "[MLflow](http://localhost:5000) · [API docs](http://localhost:8000/docs)")
    auto = st.toggle(f"Auto-refresh every {REFRESH_S} s", value=False, key="auto_refresh",
                     help="Re-reads Redis, the API and Prometheus. Pages show LIVE only while this is on.")

st.session_state["_last_full_run"] = time.time()


@st.fragment(run_every=REFRESH_S if auto else None)
def _refresher():
    if auto and time.time() - st.session_state.get("_last_full_run", 0) > REFRESH_S - 1:
        st.cache_data.clear()
        st.rerun(scope="app")


_refresher()
nav.run()
