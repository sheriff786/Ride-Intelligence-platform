# Fleet console

React + TypeScript + Vite. A MapLibre GL basemap (OpenFreeMap, no key) with deck.gl layers.
It reads the `/fleet/*` endpoints of the Ride Intelligence API through `/api`, which the dev
server and `vite preview` proxy to the API (`API_URL`, default `http://localhost:8000`).

```bash
npm install
npm run dev        # http://localhost:5173, hot reload
npm run lint       # oxlint
npm run build      # type check + production build in dist/
```

From the repository root, `make console` runs it in Docker on http://localhost:4173.

| File | Role |
|---|---|
| `src/api.ts` | Types and fetch helpers for the fleet endpoints |
| `src/App.tsx` | Layout, polling, URL state (`?driver=`, `?layer=gap`) |
| `src/components/MapView.tsx` | Map: zones, all drivers (binary attributes), selected route |
| `src/components/DriverList.tsx` | Tabs, search, paging, driver rows |
| `src/components/DriverCard.tsx` | Selected driver: trip, ETA, on time / delayed, send to zone |
| `src/hooks.ts` | Polling with cancellation; debounce |
| `src/theme.ts` | Status colours, avatar colours, time formatting |

Design, data sources and measurements: [docs/fleet_console.md](../docs/fleet_console.md).
