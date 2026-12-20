// Typed client for the fleet endpoints of the Ride Intelligence API (serving/api.py).

export type Status = 'available' | 'en_route' | 'on_trip' | 'offline'
export type Tab = 'all' | 'driving' | 'available' | 'delayed'

export interface Counts {
  all: number
  driving: number
  available: number
  en_route: number
  on_trip: number
  offline: number
  delayed: number
}

export interface Trip {
  ride_id: string
  leg: 'to_pickup' | 'to_dropoff'
  known: boolean
  pickup_zone_id: number | null
  dropoff_zone_id: number | null
  pickup_zone_name: string | null
  dropoff_zone_name: string | null
  progress: number | null
  eta_ms: number | null
  minutes_left: number | null
  on_time: boolean | null
}

export interface Driver {
  driver_id: string
  name: string
  initials: string
  plate: string
  vehicle: string
  vehicle_color: string
  service: string
  seats: number
  rating: number
  phone_masked: string
  synthetic: boolean
  status: Status
  zone_id: number
  zone_name: string
  since_ms: number
  minutes_in_status: number
  lon: number
  lat: number
  trip: Trip | null
}

export type LonLat = [number, number]

export interface Route {
  done: LonLat[]
  todo: LonLat[]
  after: LonLat[] | null
  start: LonLat
  pickup: LonLat
  dropoff: LonLat
  shape: string
}

export interface Recommendation {
  zone_id: number
  zone_name: string
  score?: number
  travel_minutes?: number
  gap?: number
  [k: string]: unknown
}

export interface DriverDetail extends Driver {
  now_ms: number
  now_local: string
  route: Route | null
  recommendations: Recommendation[]
  last_dispatch: { zone_id: string; zone_name: string; sent_ms: string } | null
}

export interface DriverPage {
  now_ms: number
  now_local: string
  counts: Counts
  total: number
  offset: number
  limit: number
  drivers: Driver[]
}

export interface Positions {
  now_ms: number
  now_local: string
  built_ms: number
  id: string[]
  lon: number[]
  lat: number[]
  s: number[] // 0 available, 1 to pickup, 2 on trip, 3 offline
  d: number[] // 1 = current leg running late
}

export interface ZoneLive {
  zone_id: number
  free_drivers: number
  forecast: number
  gap: number
}

const BASE = '/api'

async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(BASE + path, { signal })
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}: ${path}`)
  return res.json() as Promise<T>
}

export const api = {
  drivers: (tab: Tab, q: string, offset: number, limit: number, signal?: AbortSignal) =>
    get<DriverPage>(
      `/fleet/drivers?status=${tab}&q=${encodeURIComponent(q)}&offset=${offset}&limit=${limit}`,
      signal,
    ),
  driver: (id: string, signal?: AbortSignal) =>
    get<DriverDetail>(`/fleet/drivers/${encodeURIComponent(id)}`, signal),
  positions: (signal?: AbortSignal) => get<Positions>('/fleet/positions', signal),
  zones: (signal?: AbortSignal) => get<GeoJSON.FeatureCollection>('/fleet/zones.geojson', signal),
  zonesLive: (signal?: AbortSignal) => get<{ zones: ZoneLive[] }>('/fleet/zones/live', signal),
  dispatch: async (id: string, zoneId: number) => {
    const res = await fetch(`${BASE}/fleet/drivers/${encodeURIComponent(id)}/dispatch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ zone_id: zoneId }),
    })
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`)
    return res.json() as Promise<{ zone_name: string; note: string }>
  },
}
