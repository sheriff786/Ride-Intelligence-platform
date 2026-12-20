import { useEffect, useMemo, useRef, useState } from 'react'
import * as maplibregl from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import { MapboxOverlay } from '@deck.gl/mapbox'
import { GeoJsonLayer, PathLayer, ScatterplotLayer } from '@deck.gl/layers'
import type { PickingInfo } from '@deck.gl/core'
import type { DriverDetail, LonLat, Positions, ZoneLive } from '../api'
import { STATUS_BY_CODE, STATUS_COLOR } from '../theme'

// Free vector basemap, no key. If it cannot load, the zone outlines still draw the city.
const BASEMAP = 'https://tiles.openfreemap.org/styles/positron'
const NYC: [number, number] = [-73.94, 40.72]

export type ZoneTint = 'none' | 'gap'

interface Props {
  positions: Positions | null
  zones: GeoJSON.FeatureCollection | null
  zonesLive: ZoneLive[] | null
  tint: ZoneTint
  selected: DriverDetail | null
  onSelect: (id: string) => void
  filter: (code: number, delayed: number) => boolean
}

/** All drivers as one WebGL point layer (binary attributes: 20k points without 20k objects). */
function driverAttributes(p: Positions, filter: Props['filter']) {
  const idx: number[] = []
  for (let i = 0; i < p.id.length; i++) if (filter(p.s[i], p.d[i])) idx.push(i)
  const pos = new Float32Array(idx.length * 2)
  const col = new Uint8Array(idx.length * 4)
  idx.forEach((i, k) => {
    pos[2 * k] = p.lon[i]
    pos[2 * k + 1] = p.lat[i]
    const c = p.d[i] ? STATUS_COLOR.delayed : STATUS_COLOR[STATUS_BY_CODE[p.s[i]] ?? 'offline']
    col.set([c[0], c[1], c[2], 215], 4 * k)
  })
  return { idx, data: { length: idx.length, attributes: { getPosition: { value: pos, size: 2 }, getFillColor: { value: col, size: 4 } } } }
}

function gapColor(gap: number): [number, number, number, number] {
  // forecast minus free drivers: red where demand will outrun supply, faint blue where drivers pile up
  if (gap > 0) return [220, 38, 38, Math.min(30 + gap * 6, 150)]
  if (gap < 0) return [37, 99, 235, Math.min(10 + -gap * 0.6, 60)]
  return [0, 0, 0, 0]
}

export default function MapView({ positions, zones, zonesLive, tint, selected, onSelect, filter }: Props) {
  const container = useRef<HTMLDivElement>(null)
  const map = useRef<maplibregl.Map | null>(null)
  const overlay = useRef<MapboxOverlay | null>(null)
  const [hover, setHover] = useState<{ x: number; y: number; text: string } | null>(null)
  const followed = useRef<string | null>(null)

  useEffect(() => {
    if (!container.current) return
    const m = new maplibregl.Map({ container: container.current, style: BASEMAP, center: NYC, zoom: 10.4, attributionControl: { compact: true } })
    m.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'bottom-right')
    const o = new MapboxOverlay({ interleaved: false, layers: [] })
    m.addControl(o)
    map.current = m
    overlay.current = o
    return () => {
      m.remove()
      map.current = null
      overlay.current = null
    }
  }, [])

  const drivers = useMemo(() => (positions ? driverAttributes(positions, filter) : null), [positions, filter])
  const gapByZone = useMemo(() => new Map((zonesLive ?? []).map((z) => [z.zone_id, z])), [zonesLive])

  // fly to a driver the first time they are selected
  useEffect(() => {
    if (!selected || !map.current || followed.current === selected.driver_id) return
    followed.current = selected.driver_id
    map.current.flyTo({ center: [selected.lon, selected.lat], zoom: Math.max(map.current.getZoom(), 12.5), duration: 900 })
  }, [selected])

  useEffect(() => {
    if (!overlay.current) return
    const layers = []
    if (zones) {
      layers.push(
        new GeoJsonLayer({
          id: 'zones',
          data: zones,
          stroked: true,
          filled: tint !== 'none',
          getLineColor: [100, 116, 139, 70],
          lineWidthMinPixels: 0.6,
          getFillColor: (f: GeoJSON.Feature) => {
            const z = gapByZone.get(Number(f.properties?.zone_id))
            return z ? gapColor(z.gap) : [0, 0, 0, 0]
          },
          updateTriggers: { getFillColor: [zonesLive, tint] },
          pickable: tint !== 'none',
          onHover: (info: PickingInfo<GeoJSON.Feature>) => {
            if (!info.object) return setHover(null)
            const p = info.object.properties ?? {}
            const z = gapByZone.get(Number(p.zone_id))
            setHover({ x: info.x, y: info.y, text: `${p.zone_name} · ${p.borough}${z ? `\nnext 15 min: ${z.forecast} requests · ${z.free_drivers} free drivers` : ''}` })
          },
        }),
      )
    }
    if (drivers) {
      layers.push(
        new ScatterplotLayer({
          id: 'drivers',
          data: drivers.data,
          radiusUnits: 'pixels',
          getRadius: 2.6,
          radiusMinPixels: 1.6,
          pickable: true,
          autoHighlight: true,
          highlightColor: [15, 23, 42, 255],
          onClick: (info: PickingInfo) => {
            if (info.index >= 0 && positions) onSelect(positions.id[drivers.idx[info.index]])
          },
          onHover: (info: PickingInfo) => {
            if (info.index < 0 || !positions) return setHover(null)
            const i = drivers.idx[info.index]
            setHover({ x: info.x, y: info.y, text: `${positions.id[i]} · ${STATUS_BY_CODE[positions.s[i]].replace('_', ' ')}${positions.d[i] ? ' · late' : ''}` })
          },
        }),
      )
    }
    if (selected) {
      const r = selected.route
      const paths: { path: LonLat[]; color: [number, number, number, number]; dashed: boolean }[] = []
      if (r) {
        paths.push({ path: r.done, color: [100, 116, 139, 200], dashed: false })
        paths.push({ path: r.todo, color: selected.trip?.on_time === false ? [220, 38, 38, 255] : [37, 99, 235, 255], dashed: false })
        if (r.after) paths.push({ path: r.after, color: [37, 99, 235, 110], dashed: true })
      }
      layers.push(
        new PathLayer({ id: 'route', data: paths, getPath: (d) => d.path, getColor: (d) => d.color, widthUnits: 'pixels', getWidth: 4, capRounded: true, jointRounded: true }),
      )
      const pins: { p: LonLat; c: [number, number, number]; r: number }[] = []
      if (r) {
        pins.push({ p: r.pickup, c: [22, 163, 74], r: 7 })
        pins.push({ p: r.dropoff, c: [15, 23, 42], r: 7 })
      }
      pins.push({ p: [selected.lon, selected.lat], c: [255, 255, 255], r: 11 })
      layers.push(
        new ScatterplotLayer({
          id: 'selected',
          data: pins,
          getPosition: (d) => d.p,
          getFillColor: (d) => d.c,
          getLineColor: [15, 23, 42],
          stroked: true,
          lineWidthMinPixels: 2,
          radiusUnits: 'pixels',
          getRadius: (d) => d.r,
        }),
        new ScatterplotLayer({
          id: 'selected-dot',
          data: [selected],
          getPosition: (d: DriverDetail) => [d.lon, d.lat],
          getFillColor: () => (selected.trip?.on_time === false ? STATUS_COLOR.delayed : STATUS_COLOR[selected.status]),
          radiusUnits: 'pixels',
          getRadius: 6,
        }),
      )
    }
    overlay.current.setProps({ layers, getCursor: ({ isHovering }) => (isHovering ? 'pointer' : 'grab') })
  }, [zones, zonesLive, gapByZone, tint, drivers, positions, selected, onSelect])

  return (
    <div className="map-wrap">
      <div ref={container} className="map" />
      {hover && (
        <div className="map-tip" style={{ left: hover.x + 12, top: hover.y + 12 }}>
          {hover.text}
        </div>
      )}
    </div>
  )
}
