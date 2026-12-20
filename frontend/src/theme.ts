import type { Status } from './api'

// One colour per driver state, shared by the map, the list and the legend.
export type RGB = [number, number, number]

export const STATUS_COLOR: Record<Status | 'delayed', RGB> = {
  available: [22, 163, 74], // green: free, waiting for a ride
  en_route: [217, 119, 6], // amber: driving to the pickup
  on_trip: [37, 99, 235], // blue: passenger on board
  offline: [148, 163, 184], // gray
  delayed: [220, 38, 38], // red: current leg is running late
}

export const STATUS_BY_CODE: Status[] = ['available', 'en_route', 'on_trip', 'offline']

export const STATUS_LABEL: Record<Status, string> = {
  available: 'Available',
  en_route: 'To pickup',
  on_trip: 'On trip',
  offline: 'Offline',
}

export const css = (c: RGB, a = 1) => `rgba(${c[0]}, ${c[1]}, ${c[2]}, ${a})`

export function avatarColor(id: string): string {
  let h = 2166136261 // FNV-1a: neighbouring ids (D00001, D00002) get unrelated hues
  for (const ch of id) h = Math.imul(h ^ ch.charCodeAt(0), 16777619)
  h ^= h >>> 16 // murmur3 fmix32: FNV's low bits barely change with the last character
  h = Math.imul(h, 0x85ebca6b)
  h ^= h >>> 13
  h = Math.imul(h, 0xc2b2ae35)
  h ^= h >>> 16
  return `hsl(${(h >>> 0) % 360}, 55%, 45%)`
}

export function clockTime(ms: number): string {
  return new Date(ms).toLocaleTimeString('en-US', {
    timeZone: 'America/New_York',
    hour: 'numeric',
    minute: '2-digit',
  })
}

export function minutes(m: number): string {
  if (m < 1) return '<1 min'
  if (m < 60) return `${Math.round(m)} min`
  const h = Math.floor(m / 60)
  return `${h} h ${Math.round(m - h * 60)} min`
}
