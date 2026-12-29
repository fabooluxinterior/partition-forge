import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwind from '@tailwindcss/vite'
// npm run build      -> dist/      served by the desktop app
// npm run build:web  -> dist-web/  complete browser version for GitHub Pages
export default defineConfig(({ mode }) => {
  const web = mode === 'web'
  return {
    plugins: [react(), tailwind(), !web && { name: 'desktop-has-no-worker', enforce: 'pre' as const,
      transform: (code: string, id: string) => (id.endsWith('/src/engine.ts') ? code.replace("new URL('./engine.worker.ts', import.meta.url)", "''") : null) }],
    base: web ? './' : '/',
    publicDir: web ? 'public-web' : false,
    resolve: { dedupe: ['replicad'], alias: { replicad: new URL('./node_modules/replicad/dist/replicad.js', import.meta.url).pathname } },
    worker: { format: 'es' as const },
    build: { chunkSizeWarningLimit: 3000, outDir: web ? 'dist-web' : 'dist' },
    server: { proxy: { '/api': 'http://127.0.0.1:8765' } },
  }
})
