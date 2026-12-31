import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  base: '/',
  plugins: [react()],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: false,
    target: 'es2022',
    assetsDir: 'console-assets',
    rollupOptions: {
      output: {
        entryFileNames: 'console-assets/[name]-[hash].js',
        chunkFileNames: 'console-assets/[name]-[hash].js',
        assetFileNames: 'console-assets/[name]-[hash][extname]',
        manualChunks(id) {
          if (id.includes('node_modules/katex') || id.includes('node_modules\\katex')) {
            return 'katex';
          }
          if (id.includes('node_modules/react') || id.includes('node_modules/scheduler')) {
            return 'react-vendor';
          }
          if (id.includes('node_modules/lucide-react')) {
            return 'icons';
          }
          return undefined;
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      '/console-api': { target: 'http://127.0.0.1:1616', changeOrigin: false },
      '/v1': { target: 'http://127.0.0.1:1616', changeOrigin: false },
      '/dsh': { target: 'http://127.0.0.1:1616', changeOrigin: false, ws: true },
      '/brand': { target: 'http://127.0.0.1:1616', changeOrigin: false },
    },
  },
});
