import { fileURLToPath, URL } from "node:url"
import { defineConfig } from "vitest/config"
import vue from "@vitejs/plugin-vue"

export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: {
      "@": fileURLToPath(new URL("./src", import.meta.url)),
    },
  },
  server: {
    host: true,
    port: 38417,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:29173",
        changeOrigin: true,
      },
    },
  },
  preview: {
    host: true,
    port: 38417,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:29173",
        changeOrigin: true,
      },
    },
  },
  test: {
    environment: "happy-dom",
    include: ["src/**/*.test.ts", "src/**/*.spec.ts"],
    globals: false,
  },
})
