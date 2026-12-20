import { useCallback, useEffect, useState } from 'react'
import { api, type Tab } from './api'
import { useDebounced, usePolling } from './hooks'
import DriverList from './components/DriverList'
import DriverCard from './components/DriverCard'
import MapView, { type ZoneTint } from './components/MapView'
import { STATUS_COLOR, css } from './theme'
import './App.css'

const PAGE = 50

// Map filter per list tab: status code (0 available, 1 to pickup, 2 on trip, 3 offline) and late flag.
const MAP_FILTER: Record<Tab, (s: number, d: number) => boolean> = {
  all: () => true,
  driving: (s) => s === 1 || s === 2,
  available: (s) => s === 0,
  delayed: (s, d) => (s === 1 || s === 2) && d === 1,
}

function Kpi({ label, value, color }: { label: string; value: number | undefined; color?: string }) {
  return (
    <div className="kpi">
      <span className="muted small">
        {color && <span className="dot" style={{ background: color }} />}
        {label}
      </span>
      <b>{value === undefined ? '–' : value.toLocaleString()}</b>
    </div>
  )
}

export default function App() {
  const [tab, setTab] = useState<Tab>('all')
  const [query, setQuery] = useState('')
  const [page, setPage] = useState({ key: '', offset: 0 })
  const [selectedId, setSelectedId] = useState<string | null>(() => new URLSearchParams(location.search).get('driver'))
  const [tint, setTint] = useState<ZoneTint>(() => (new URLSearchParams(location.search).get('layer') === 'gap' ? 'gap' : 'none'))
  const [zones, setZones] = useState<GeoJSON.FeatureCollection | null>(null)
  const q = useDebounced(query, 250)

  // the page resets to the first one whenever the tab or the search changes
  const pageKey = `${tab}|${q}`
  const offset = page.key === pageKey ? page.offset : 0
  const setOffset = (o: number) => setPage({ key: pageKey, offset: o })
  useEffect(() => {
    // ?driver=<id> opens a driver; the URL follows the selection so a view can be shared
    const url = new URL(location.href)
    if (selectedId) url.searchParams.set('driver', selectedId)
    else url.searchParams.delete('driver')
    if (tint === 'gap') url.searchParams.set('layer', 'gap')
    else url.searchParams.delete('layer')
    history.replaceState(null, '', url)
  }, [selectedId, tint])
  useEffect(() => {
    const ctrl = new AbortController()
    api.zones(ctrl.signal).then(setZones).catch(() => undefined)
    return () => ctrl.abort()
  }, [])

  const list = usePolling((s) => api.drivers(tab, q, offset, PAGE, s), 5000, [tab, q, offset])
  const positions = usePolling((s) => api.positions(s), 3000, [])
  const detail = usePolling((s) => (selectedId ? api.driver(selectedId, s) : Promise.resolve(null)), 3000, [selectedId])
  const zonesLive = usePolling((s) => (tint === 'none' ? Promise.resolve(null) : api.zonesLive(s)), 15000, [tint])

  const select = useCallback((id: string) => setSelectedId(id), [])
  const filter = MAP_FILTER[tab]
  const counts = list.data?.counts ?? null
  const clock = positions.data?.now_local ?? list.data?.now_local
  const error = list.error ?? positions.error

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo">RI</span>
          <div>
            <h1>Fleet console</h1>
            <span className="muted small">NYC ride-hailing · replay clock {clock ? clock.slice(0, 16) : '–'}</span>
          </div>
        </div>
        <div className="kpis">
          <Kpi label="Drivers" value={counts?.all} />
          <Kpi label="To pickup" value={counts?.en_route} color={css(STATUS_COLOR.en_route)} />
          <Kpi label="On trip" value={counts?.on_trip} color={css(STATUS_COLOR.on_trip)} />
          <Kpi label="Available" value={counts?.available} color={css(STATUS_COLOR.available)} />
          <Kpi label="Delayed" value={counts?.delayed} color={css(STATUS_COLOR.delayed)} />
        </div>
        <label className="toggle">
          <input type="checkbox" checked={tint === 'gap'} onChange={(e) => setTint(e.target.checked ? 'gap' : 'none')} />
          Demand gap by zone
        </label>
      </header>

      {error && <div className="banner">API unreachable or failing: {error}. Showing the last data received.</div>}

      <main className="main">
        <DriverList
          tab={tab}
          onTab={setTab}
          query={query}
          onQuery={setQuery}
          counts={counts}
          drivers={list.data?.drivers ?? []}
          total={list.data?.total ?? 0}
          offset={offset}
          limit={PAGE}
          onPage={setOffset}
          selectedId={selectedId}
          onSelect={select}
          loading={!list.data}
        />
        <div className="stage">
          <MapView positions={positions.data} zones={zones} zonesLive={zonesLive.data?.zones ?? null} tint={tint} selected={detail.data} onSelect={select} filter={filter} />
          <div className="legend">
            {(['available', 'en_route', 'on_trip', 'delayed'] as const).map((k) => (
              <span key={k}>
                <span className="dot" style={{ background: css(STATUS_COLOR[k]) }} />
                {{ available: 'Available', en_route: 'To pickup', on_trip: 'On trip', delayed: 'Delayed' }[k]}
              </span>
            ))}
            {tint === 'gap' && <span className="muted">· red zones: forecast &gt; free drivers</span>}
          </div>
          {detail.data && <DriverCard d={detail.data} onClose={() => setSelectedId(null)} onDispatched={() => undefined} />}
        </div>
      </main>
    </div>
  )
}
