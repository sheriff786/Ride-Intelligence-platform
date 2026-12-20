import type { Counts, Driver, Tab } from '../api'
import { STATUS_COLOR, STATUS_LABEL, avatarColor, css, minutes } from '../theme'

interface Props {
  tab: Tab
  onTab: (t: Tab) => void
  query: string
  onQuery: (q: string) => void
  counts: Counts | null
  drivers: Driver[]
  total: number
  offset: number
  limit: number
  onPage: (offset: number) => void
  selectedId: string | null
  onSelect: (id: string) => void
  loading: boolean
}

const TABS: { key: Tab; label: string; count: (c: Counts) => number }[] = [
  { key: 'all', label: 'All', count: (c) => c.all },
  { key: 'driving', label: 'Driving', count: (c) => c.driving },
  { key: 'available', label: 'Available', count: (c) => c.available },
  { key: 'delayed', label: 'Delayed', count: (c) => c.delayed },
]

export function Avatar({ id, initials, size = 40 }: { id: string; initials: string; size?: number }) {
  return (
    <div className="avatar" style={{ background: avatarColor(id), width: size, height: size, fontSize: size * 0.38 }} aria-hidden>
      {initials}
    </div>
  )
}

export function StatusPill({ d }: { d: Pick<Driver, 'status' | 'trip'> }) {
  const late = d.trip?.on_time === false
  const c = late ? STATUS_COLOR.delayed : STATUS_COLOR[d.status]
  return (
    <span className="pill" style={{ color: css(c), background: css(c, 0.1) }}>
      <span className="dot" style={{ background: css(c) }} />
      {late ? 'Delayed' : STATUS_LABEL[d.status]}
    </span>
  )
}

function Progress({ value, late }: { value: number; late: boolean }) {
  return (
    <div className="progress" role="progressbar" aria-valuenow={Math.round(value * 100)} aria-valuemin={0} aria-valuemax={100}>
      <div style={{ width: `${Math.round(value * 100)}%`, background: late ? css(STATUS_COLOR.delayed) : css(STATUS_COLOR.on_trip) }} />
    </div>
  )
}

function Row({ d, active, onSelect }: { d: Driver; active: boolean; onSelect: () => void }) {
  const t = d.trip
  return (
    <button className={`row ${active ? 'active' : ''}`} onClick={onSelect}>
      <Avatar id={d.driver_id} initials={d.initials} />
      <div className="row-body">
        <div className="row-top">
          <span className="name">{d.name}</span>
          <StatusPill d={d} />
        </div>
        <div className="muted small">
          {d.driver_id} · {d.plate} · {d.vehicle}
        </div>
        {t && t.known ? (
          <>
            <div className="small trip-line">
              <span className="truncate">{t.leg === 'to_pickup' ? `→ pickup in ${t.pickup_zone_name}` : `${t.pickup_zone_name} → ${t.dropoff_zone_name}`}</span>
              {t.minutes_left !== null && <span className="muted">{t.on_time === false ? 'overdue' : minutes(t.minutes_left)}</span>}
            </div>
            {t.progress !== null && <Progress value={t.progress} late={t.on_time === false} />}
          </>
        ) : (
          <div className="small muted truncate">
            {d.status === 'available' ? `Waiting in ${d.zone_name} · ${minutes(d.minutes_in_status)}` : d.zone_name}
          </div>
        )}
      </div>
    </button>
  )
}

export default function DriverList(p: Props) {
  const last = Math.min(p.offset + p.limit, p.total)
  return (
    <aside className="sidebar">
      <div className="sidebar-head">
        <h2>Drivers</h2>
        <input className="search" type="search" placeholder="Search name, plate, driver id or zone" value={p.query} onChange={(e) => p.onQuery(e.target.value)} aria-label="Search drivers" />
        <div className="tabs" role="tablist">
          {TABS.map((t) => (
            <button key={t.key} role="tab" aria-selected={p.tab === t.key} className={`tab ${p.tab === t.key ? 'on' : ''}`} onClick={() => p.onTab(t.key)}>
              {t.label}
              <span className="count">{p.counts ? t.count(p.counts).toLocaleString() : '–'}</span>
            </button>
          ))}
        </div>
      </div>
      <div className={`rows ${p.loading ? 'loading' : ''}`}>
        {p.drivers.map((d) => (
          <Row key={d.driver_id} d={d} active={d.driver_id === p.selectedId} onSelect={() => p.onSelect(d.driver_id)} />
        ))}
        {!p.drivers.length && <div className="empty muted">No drivers match.</div>}
      </div>
      <div className="pager">
        <span className="muted small">
          {p.total ? `${(p.offset + 1).toLocaleString()}–${last.toLocaleString()} of ${p.total.toLocaleString()}` : '0'}
        </span>
        <div>
          <button disabled={p.offset === 0} onClick={() => p.onPage(Math.max(p.offset - p.limit, 0))}>‹ Prev</button>
          <button disabled={last >= p.total} onClick={() => p.onPage(p.offset + p.limit)}>Next ›</button>
        </div>
      </div>
    </aside>
  )
}
