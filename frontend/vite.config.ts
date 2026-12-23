import { fileURLToPath } from 'node:url'
import tailwindcss from '@tailwindcss/vite'
import { tanstackRouter } from '@tanstack/router-plugin/vite'
import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), [
    'VITE_API_PROXY',
    'VITE_MEDIA_PROXY',
    'VITE_LIVE_PROXY',
  ])
  const proxy = {
    '/api': {
      target: env.VITE_API_PROXY_TARGET || 'http://localhost:8000',
      changeOrigin: true,
      // The realtime WebSocket (/api/v1/realtime) goes through the same proxy
      ws: true,
    },
    '/media': {
      target: env.VITE_MEDIA_PROXY_TARGET || 'http://localhost:8889',
      changeOrigin: true,
      rewrite: (path: string) => path.replace(/^\/media/, ''),
    },
    // ML node: live boxes and model switches
    '/live': {
      target: env.VITE_LIVE_PROXY_TARGET || 'http://localhost:8090',
      changeOrigin: true,
    },
  }

  return {
    // The gateway serves the landing at / and this app under /app/
    base: '/app/',
    plugins: [tanstackRouter({ target: 'react', autoCodeSplitting: true }), react(), tailwindcss()],
    resolve: {
      alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
    },
    server: { proxy },
    preview: { proxy },
  }
})
