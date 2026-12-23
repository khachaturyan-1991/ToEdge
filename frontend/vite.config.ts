import path from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The app is served by the Python backend under /app; in dev, API calls are proxied to it.
export default defineConfig({
  base: '/app/',
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { '@': path.resolve(import.meta.dirname, './src') },
  },
  build: {
    // Served from local disk to a local browser; routes are already lazy-loaded, so the
    // shared React/Radix chunk (~180 kB gzip) is acceptable.
    chunkSizeWarningLimit: 700,
  },
  server: {
    proxy: {
      '/api': {
        target: process.env.TOEDGE_API_URL ?? 'http://127.0.0.1:8080',
        // Keep the browser's Host header: the API refuses writes whose Origin does not match it.
        changeOrigin: false,
      },
    },
  },
})
