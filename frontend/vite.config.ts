import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The console talks to the FastAPI service through /api, so the browser never needs CORS.
// API_URL overrides the target (default: the API published by docker compose).
const target = process.env.API_URL ?? 'http://localhost:8000'

export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 2500 }, // maplibre + deck.gl are ~2 MB minified; one chunk is fine for an ops console
  server: {
    port: 5173,
    proxy: { '/api': { target, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, '') } },
  },
  preview: {
    port: 4173,
    proxy: { '/api': { target, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, '') } },
  },
})
