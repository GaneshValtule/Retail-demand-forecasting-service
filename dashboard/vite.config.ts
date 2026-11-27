import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

// In dev, /api/* is proxied to the FastAPI service with the /api prefix stripped,
// mirroring the nginx config used in production.
//
// VITE_BASE_PATH (default "/") is the absolute path the site is served from. Keep it absolute (not "./"):
// with BrowserRouter, relative asset URLs would break on deep links such as /products/FOODS_1_001.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const base = (env.VITE_BASE_PATH || "/").replace(/\/*$/, "/");

  return {
    base,
    plugins: [react()],
    build: {
      rollupOptions: {
        output: {
          manualChunks(id: string) {
            if (!id.includes("node_modules")) return undefined;
            return /recharts|d3-|victory-vendor|lodash/.test(id) ? "charts" : "vendor";
          },
        },
      },
    },
    server: {
      port: 5173,
      proxy: {
        "/api": {
          target: "http://localhost:8000",
          changeOrigin: true,
          rewrite: (path: string) => path.replace(/^\/api/, ""),
        },
      },
    },
  };
});
