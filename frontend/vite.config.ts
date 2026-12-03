import { readFileSync } from 'node:fs'
import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), 'DEV_')
  if (Boolean(env.DEV_HTTPS_CERT) !== Boolean(env.DEV_HTTPS_KEY)) {
    throw new Error('Set both DEV_HTTPS_CERT and DEV_HTTPS_KEY to enable HTTPS.')
  }

  const https = env.DEV_HTTPS_CERT && env.DEV_HTTPS_KEY
    ? {
        cert: readFileSync(env.DEV_HTTPS_CERT),
        key: readFileSync(env.DEV_HTTPS_KEY),
      }
    : undefined

  return {
    plugins: [react()],
    server: {
      host: '0.0.0.0',
      https,
      allowedHosts: [
        'localhost',
        '3f9408807fa240e48d5c0e1286ff7797.preview.quickuc.com',
        '.preview.quickuc.com',
      ],
      proxy: {
        '/api': 'http://localhost:5000'
      }
    }
  }
})
