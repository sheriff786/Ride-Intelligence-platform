import { useEffect, useRef, useState } from 'react'

/** Calls `load` now and every `ms` milliseconds; aborts the request in flight on change/unmount.
 *  The last good value is kept when a poll fails, and the error is reported beside it. */
export function usePolling<T>(load: (signal: AbortSignal) => Promise<T>, ms: number, deps: unknown[]) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const loadRef = useRef(load)
  useEffect(() => {
    loadRef.current = load
  })

  useEffect(() => {
    let stopped = false
    let ctrl = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    const tick = async () => {
      ctrl = new AbortController()
      try {
        const value = await loadRef.current(ctrl.signal)
        if (!stopped) {
          setData(value)
          setError(null)
        }
      } catch (e) {
        if (!stopped && (e as Error).name !== 'AbortError') setError((e as Error).message)
      }
      if (!stopped) timer = setTimeout(tick, ms)
    }
    tick()
    return () => {
      stopped = true
      ctrl.abort()
      clearTimeout(timer)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ms, ...deps])

  return { data, error, setData }
}

export function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value)
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms)
    return () => clearTimeout(t)
  }, [value, ms])
  return v
}
