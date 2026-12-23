import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The API (uvicorn api.main:app) runs on :8000; proxy it so the browser sees one origin.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': { target: 'http://localhost:8000', changeOrigin: true },
    },
  },
})
