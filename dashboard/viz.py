"""Visual system for the console: palette, TLC zone-polygon maps (PyDeck), Plotly chart style.

Colour by job (dataviz reference palette, dark-mode steps - the console runs dark):
    identity     categorical slots in fixed order: blue, orange, aqua (never cycled)
    magnitude    one hue, dark -> light on the dark surface: demand = blue, drivers = orange
    polarity     diverging blue <-> red through a neutral gray: surplus vs shortage of drivers
    state        status colours are reserved for alerts/health and always come with a label
"""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

# ---- chrome + ink (dark)
SURFACE, PLANE = "#191919", "#0b0b0b"
INK, INK_2 = "#efefef", "#9c9c9c"
GRID, AXIS = "#303030", "#474747"

# ---- categorical, fixed order
S1, S2, S3 = "#338ced", "#e76624", "#00a888"
# ---- status (reserved)
GOOD, WARNING, SERIOUS, CRITICAL = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"

# ---- ramps: low (recedes into the dark surface) -> high
SEQ_BLUE = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]
SEQ_ORANGE = ["#4a230d", "#7a3612", "#b04c1a", "#e76624", "#f08a55", "#f6b08a", "#fbd5bf"]
# diverging: surplus (blue) ... balanced (gray) ... shortage (red); equal steps per arm
DIVERGING = ["#84b9f3", "#338ced", "#1b64be", "#383838", "#a52f30", "#eb6263", "#f5a3a3"]

FILL_ALPHA = 215
NYC_VIEW = pdk.ViewState(latitude=40.705, longitude=-73.94, zoom=9.6, pitch=0, bearing=0)


def _rgb(hex_: str) -> list[int]:
    return [int(hex_[i:i + 2], 16) for i in (1, 3, 5)]


def ramp_color(t: float, stops: list[str]) -> list[int]:
    """t in [0, 1] -> RGB interpolated along the stops."""
    if t != t:                                               # NaN: no data -> neutral
        return _rgb("#2a2a2a")
    t = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    a, b, f = _rgb(stops[i]), _rgb(stops[i + 1]), t - i
    return [round(a[k] + (b[k] - a[k]) * f) for k in range(3)]


def sequential(values: pd.Series, stops: list[str], vmax: float | None = None) -> tuple[list[list[int]], float]:
    vmax = float(vmax or values.quantile(0.98) or 1.0)
    return [ramp_color(v / vmax, stops) for v in values.astype(float)], vmax


def diverging(values: pd.Series, limit: float = 1.0) -> list[list[int]]:
    """values in [-limit, limit]; negative = surplus (blue), positive = shortage (red)."""
    return [ramp_color((v / limit + 1) / 2, DIVERGING) for v in values.astype(float)]


# ------------------------------------------------------------------ maps
ZONE_LAYER = "zones"          # layer id: st.pydeck_chart(on_select=...) reports picks under this key


def zone_map(df: pd.DataFrame, colors: list[list[int]], tooltip_html: str, *, height_col: str | None = None,
             elevation_scale: float = 40, highlight: list[int] | None = None, arcs: pd.DataFrame | None = None,
             view: pdk.ViewState | None = None, height: int = 560, labels: pd.DataFrame | None = None) -> pdk.Deck:
    """df: rows from data.zones() (+ any columns used in tooltip_html as {col}).
    One deck feature per polygon ring, so multi-part zones (islands) draw fully.
    labels: optional callouts, columns lon, lat, text (drawn in text ink with a dark halo); callouts close
    to each other are nudged apart vertically so they never overprint."""
    feats = []
    for (_, row), color in zip(df.iterrows(), colors):
        props = {k: (None if pd.isna(v) else v) for k, v in row.items() if k != "rings"}
        props["fill"] = [*color, FILL_ALPHA]
        props["elev"] = float(row[height_col]) if height_col and pd.notna(row[height_col]) else 0.0
        props["line"] = _rgb(INK) + [255] if highlight and row["zone_id"] in highlight else _rgb(SURFACE) + [255]
        props["lw"] = 120 if highlight and row["zone_id"] in highlight else 0   # metres; min 1 px below
        for ring in row["rings"]:
            feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": props})
    layers = [pdk.Layer(
        "GeoJsonLayer", {"type": "FeatureCollection", "features": feats}, id=ZONE_LAYER, pickable=True, auto_highlight=True,
        highlight_color=[255, 255, 255, 60], stroked=True, filled=True, extruded=bool(height_col),
        # pydeck turns every string into a JS expression, so no string-valued settings here (e.g. units)
        get_fill_color="properties.fill", get_line_color="properties.line", get_line_width="properties.lw",
        line_width_min_pixels=0.6, get_elevation="properties.elev", elevation_scale=elevation_scale, wireframe=False)]
    if arcs is not None and len(arcs):
        layers.append(pdk.Layer(
            "ArcLayer", arcs, get_source_position=["from_lon", "from_lat"], get_target_position=["to_lon", "to_lat"],
            get_source_color=_rgb(INK) + [230], get_target_color=_rgb(S3) + [255], get_width="width",
            pickable=False, great_circle=False))
    if labels is not None and len(labels):
        labels = _spread(labels)
        layers.append(pdk.Layer(
            "TextLayer", labels, id="callouts", get_position=["lon", "lat"], get_text="text", get_size=13,
            get_pixel_offset="offset", font_family=pdk.types.String('system-ui, "Segoe UI", sans-serif'),
            get_color=_rgb(INK) + [255], font_weight=600, outline_width=4, outline_color=_rgb(PLANE) + [255],
            font_settings={"sdf": True}, pickable=False))
    v = view or NYC_VIEW
    if height_col and v.pitch == 0:
        v = pdk.ViewState(latitude=v.latitude, longitude=v.longitude, zoom=v.zoom, pitch=45, bearing=-15)
    return pdk.Deck(layers=layers, initial_view_state=v, map_provider="carto", map_style="dark", height=height,
                    tooltip={"html": tooltip_html, "style": {"backgroundColor": SURFACE, "color": INK, "fontSize": "12px",
                                                            "border": f"1px solid {AXIS}", "padding": "8px"}})


def _spread(labels: pd.DataFrame, dlat: float = 0.025, dlon: float = 0.12, step: int = 18) -> pd.DataFrame:
    """Pixel offsets for callouts: each label sits `step` px below any earlier, nearby label."""
    labels = labels.sort_values("lat", ascending=False).reset_index(drop=True)
    dy = []
    for i, r in labels.iterrows():
        near = [dy[j] for j in range(i) if abs(labels.at[j, "lat"] - r.lat) < dlat and abs(labels.at[j, "lon"] - r.lon) < dlon]
        dy.append(max(near) + step if near else 0)
    return labels.assign(offset=[[0, d] for d in dy])


def legend_gradient(title: str, stops: list[str], left: str, right: str, middle: str | None = None) -> None:
    grad = ", ".join(stops)
    mid = f'<span style="position:absolute;left:50%;transform:translateX(-50%)">{html.escape(middle)}</span>' if middle else ""
    st.markdown(
        f"""<div style="font-size:12px;color:{INK_2};margin:4px 0 10px 0;max-width:420px">
        <div style="color:{INK};margin-bottom:4px">{html.escape(title)}</div>
        <div style="height:10px;border-radius:4px;background:linear-gradient(90deg,{grad})"></div>
        <div style="position:relative;display:flex;justify-content:space-between;margin-top:3px">
        <span>{html.escape(left)}</span>{mid}<span>{html.escape(right)}</span></div></div>""",
        unsafe_allow_html=True)


# ------------------------------------------------------------------ charts
def style(fig: go.Figure, *, height: int = 320, y_title: str = "", x_title: str = "", legend: bool = True,
          hover: str = "x unified") -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=60, r=24, t=36, b=40), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', color=INK_2, size=12),
        hovermode=hover, showlegend=legend, hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font_color=INK),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(color=INK_2), title=None))
    fig.update_xaxes(title=x_title or None, showgrid=False, linecolor=AXIS, tickcolor=AXIS, zeroline=False)
    fig.update_yaxes(automargin=True, title=y_title or None, gridcolor=GRID, gridwidth=1, linecolor=AXIS, zeroline=False, rangemode="tozero")
    return fig


def line(fig: go.Figure, x, y, name: str, color: str, *, dash: str | None = None, hover_fmt: str = ",.0f") -> None:
    fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=2, dash=dash),
                             hovertemplate=f"%{{y:{hover_fmt}}}<extra>{html.escape(name)}</extra>"))


def end_label(fig: go.Figure, x, y, text: str) -> None:
    """Direct label at a line's end, in text ink (never the series colour)."""
    fig.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor="left", xshift=6, font=dict(color=INK_2, size=11))


def kpi(col, label: str, value: str, delta: str | None = None, help_: str | None = None, *, arrow: bool = True) -> None:
    """Deltas are neutral (off): more requests or drivers is not by itself good or bad.
    arrow=False for a context note that is not a change (e.g. '9,063 busy')."""
    col.metric(label, value, delta, help=help_, border=True, delta_color="off", delta_arrow="auto" if arrow else "off")


def status_badge(state: str, label: str | None = None) -> str:
    """Status always ships with an icon + label, never colour alone."""
    color, icon = {"firing": (CRITICAL, "●"), "pending": (WARNING, "▲"), "inactive": (GOOD, "✓")}.get(state, (INK_2, "?"))
    label = label or {"inactive": "ok"}.get(state, state)
    return f'<span style="color:{color}">{icon}</span> <span style="color:{INK}">{label}</span>'


def health_badge(name: str, ok: bool) -> str:
    color, icon, word = (GOOD, "✓", "up") if ok else (CRITICAL, "●", "down")
    return f'<span style="color:{color}">{icon}</span> <span style="color:{INK}">{html.escape(name)}: {word}</span>'


# ------------------------------------------------------------------ console chrome (live design)
_CHROME_CSS = f"""<style>
@keyframes ri-pulse {{ 0% {{ box-shadow: 0 0 0 0 rgba(10,172,35,.7) }} 70% {{ box-shadow: 0 0 0 8px rgba(10,172,35,0) }}
                      100% {{ box-shadow: 0 0 0 0 rgba(10,172,35,0) }} }}
.ri-head {{ display:flex; align-items:center; gap:14px; flex-wrap:wrap; padding:4px 0 14px 0;
           border-bottom:1px solid {GRID}; margin-bottom:14px }}
.ri-mark {{ width:34px; height:34px; border-radius:8px; background:linear-gradient(135deg,{S1},{S3});
           display:flex; align-items:center; justify-content:center; color:{PLANE}; font-weight:800; font-size:15px }}
.ri-brand {{ font-size:22px; font-weight:700; color:{INK}; letter-spacing:-.01em }}
.ri-sub {{ font-size:13px; color:{INK_2} }}
.ri-live {{ margin-left:auto; display:flex; align-items:center; gap:8px; border:1px solid {AXIS}; border-radius:999px;
           padding:5px 12px; font-size:13px; color:{INK}; background:{SURFACE} }}
.ri-dot {{ width:9px; height:9px; border-radius:50%; background:{GOOD}; animation:ri-pulse 2s infinite }}
.ri-dot.off {{ background:{INK_2}; animation:none }}
.ri-top {{ border-left:3px solid {AXIS}; padding:2px 0 2px 12px; margin:0 0 14px 0 }}
.ri-top h4 {{ font-size:14px; color:{INK}; margin:0 0 6px 0; padding:0 }}
.ri-row {{ display:flex; justify-content:space-between; gap:10px; padding:4px 0; border-bottom:1px solid {GRID} }}
.ri-row:last-child {{ border-bottom:none }}
.ri-name {{ color:{S1}; font-weight:600; font-size:14px }}
.ri-meta {{ color:{INK_2}; font-size:12px }}
.ri-num {{ color:{INK}; font-weight:700; font-size:18px; white-space:nowrap }}
.ri-card {{ border:1px solid {GRID}; border-radius:10px; padding:12px 14px; background:{SURFACE}; margin-bottom:12px }}
.ri-card .t {{ font-size:15px; font-weight:700; color:{INK} }}
.ri-card .s {{ font-size:12px; color:{INK_2}; margin-bottom:8px }}
.ri-grid {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:6px 12px }}
.ri-grid .k {{ font-size:11px; color:{INK_2} }}
.ri-grid .v {{ font-size:18px; font-weight:700; color:{INK} }}
</style>"""


def chrome_css() -> None:
    st.markdown(_CHROME_CSS, unsafe_allow_html=True)


def header_bar(title: str, subtitle: str, clock: str | None, every_s: int | None) -> None:
    """Brand + page title on the left, the LIVE pill (stream clock + refresh cadence) on the right.
    The pill pulses only while auto-refresh is on: 'live' must mean the page is actually updating."""
    if clock is None:
        pill = '<span class="ri-dot off"></span>No stream data'
    elif every_s:
        pill = f'<span class="ri-dot"></span><b>LIVE</b>&nbsp;{html.escape(clock)} NYC · updates every {every_s} s'
    else:
        pill = f'<span class="ri-dot off"></span><b>PAUSED</b>&nbsp;{html.escape(clock)} NYC · turn on auto-refresh'
    st.markdown(
        f'<div class="ri-head"><div class="ri-mark">RI</div><div><div class="ri-brand">{html.escape(title)}</div>'
        f'<div class="ri-sub">{html.escape(subtitle)}</div></div><div class="ri-live">{pill}</div></div>',
        unsafe_allow_html=True)


def top_list(title: str, rows: list[tuple[str, str, str]]) -> None:
    """TLC-style ranked list: zone name (blue) + borough line, big number right, left rule."""
    body = "".join(f'<div class="ri-row"><div><div class="ri-name">{i}. {html.escape(n)}</div>'
                   f'<div class="ri-meta">{html.escape(m)}</div></div><div class="ri-num">{html.escape(v)}</div></div>'
                   for i, (n, m, v) in enumerate(rows, 1))
    st.markdown(f'<div class="ri-top"><h4>{html.escape(title)}</h4>{body}</div>', unsafe_allow_html=True)


def zone_card(name: str, meta: str, cells: list[tuple[str, str]], verdict: str, short: bool) -> None:
    """Selected-zone detail. The verdict is text + a polarity colour from the diverging ramp's light ends."""
    color = DIVERGING[-1] if short else DIVERGING[0]
    grid = "".join(f'<div><div class="k">{html.escape(k)}</div><div class="v">{html.escape(v)}</div></div>' for k, v in cells)
    st.markdown(f'<div class="ri-card"><div class="t">{html.escape(name)}</div><div class="s">{html.escape(meta)}</div>'
                f'<div class="ri-grid">{grid}</div><div style="margin-top:8px;font-weight:600;color:{color}">'
                f'{"▲" if short else "▼"} {html.escape(verdict)}</div></div>', unsafe_allow_html=True)
