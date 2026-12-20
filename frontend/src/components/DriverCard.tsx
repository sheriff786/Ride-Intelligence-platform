import { useState } from 'react'
import { api, type DriverDetail } from '../api'
import { clockTime, minutes } from '../theme'
import { Avatar, StatusPill } from './DriverList'

// What the driver's zone in Redis means depends on the status (streaming/simulator.py events).
const ZONE_LABEL: Record<DriverDetail['status'], string> = {
  available: 'Waiting in',
  en_route: 'Matched in',
  on_trip: 'Picked up in',
  offline: 'Last zone',
}

/** The selected driver over the map: identity, current leg, and a repositioning action when idle. */
export default function DriverCard({ d, onClose, onDispatched }: { d: DriverDetail; onClose: () => void; onDispatched: () => void }) {
  const [sending, setSending] = useState<number | null>(null)
  const [message, setMessage] = useState<string | null>(null)
  const t = d.trip

  const send = async (zoneId: number) => {
    setSending(zoneId)
    setMessage(null)
    try {
      const res = await api.dispatch(d.driver_id, zoneId)
      setMessage(`Sent to ${res.zone_name}. ${res.note}.`)
      onDispatched()
    } catch (e) {
      setMessage(`Could not send: ${(e as Error).message}`)
    } finally {
      setSending(null)
    }
  }

  return (
    <section className="card" aria-label={`Driver ${d.name}`}>
      <header className="card-head">
        <Avatar id={d.driver_id} initials={d.initials} size={48} />
        <div className="grow">
          <div className="row-top">
            <h3>{d.name}</h3>
            <StatusPill d={d} />
          </div>
          <div className="muted small">
            {d.driver_id} · ★ {d.rating.toFixed(2)} · {d.phone_masked}
          </div>
        </div>
        <button className="icon" onClick={onClose} aria-label="Close">×</button>
      </header>

      <dl className="facts">
        <div><dt>Vehicle</dt><dd>{d.vehicle_color} {d.vehicle}</dd></div>
        <div><dt>Plate</dt><dd>{d.plate}</dd></div>
        <div><dt>Service</dt><dd>{d.service} · {d.seats} seats</dd></div>
        <div><dt>{ZONE_LABEL[d.status]}</dt><dd>{d.zone_name}</dd></div>
      </dl>

      {t && t.known && (
        <div className="leg">
          <div className="stops">
            <div className="stop"><span className="pin pickup" /> <div><div className="small muted">Pickup</div>{t.pickup_zone_name}</div></div>
            <div className="stop"><span className="pin dropoff" /> <div><div className="small muted">Drop-off</div>{t.dropoff_zone_name}</div></div>
          </div>
          <div className="leg-stats">
            <div><span className="muted small">{t.leg === 'to_pickup' ? 'Driving to pickup' : 'Passenger on board'}</span><b>{minutes(d.minutes_in_status)} so far</b></div>
            <div><span className="muted small">Predicted arrival</span><b>{t.eta_ms ? clockTime(t.eta_ms) : '–'}</b></div>
            <div>
              <span className="muted small">Status</span>
              <b className={t.on_time === false ? 'late' : 'ok'}>{t.on_time === null ? '–' : t.on_time ? `On time · ${minutes(t.minutes_left ?? 0)} left` : 'Delayed'}</b>
            </div>
          </div>
          <p className="footnote">Arrival is the ETA model's prediction for this zone pair and hour. Delayed means the leg has run longer than 90% of comparable trips take (calibrated on held-out trips). The line on the map is straight, not a road route.</p>
        </div>
      )}
      {t && !t.known && <p className="muted small">Trip details are not in the store yet (ride {t.ride_id.slice(0, 8)}…).</p>}

      {d.status === 'available' && (
        <div className="recs">
          <div className="small muted">Send to a zone that will be short of drivers (next 15 min)</div>
          {d.recommendations.length ? (
            d.recommendations.map((r) => (
              <button key={r.zone_id} className="rec" disabled={sending !== null} onClick={() => send(r.zone_id)}>
                <span className="truncate">{r.zone_name}</span>
                <span className="muted small">
                  {typeof r.travel_minutes === 'number' ? `${Math.round(r.travel_minutes)} min away` : ''}
                  {typeof r.shortfall === 'number' ? ` · short ${Math.round(r.shortfall as number)}` : ''}
                </span>
                <span className="go">{sending === r.zone_id ? '…' : 'Send'}</span>
              </button>
            ))
          ) : (
            <div className="small">No nearby zone is short of drivers: stay.</div>
          )}
          {d.last_dispatch && <div className="small muted">Last instruction: go to {d.last_dispatch.zone_name} ({clockTime(Number(d.last_dispatch.sent_ms))})</div>}
          {message && <div className="small">{message}</div>}
        </div>
      )}
      {d.synthetic && <p className="footnote">Name, plate, vehicle and phone are generated; status, zone and trips come from the live replay.</p>}
    </section>
  )
}
