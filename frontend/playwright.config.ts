import { defineConfig, devices } from "@playwright/test";

// Starts the real API (uvicorn) and the built app, then drives the app in LIVE mode.
const API_PORT = 8765;
const APP_PORT = 4173;

export default defineConfig({
  testDir: "e2e",
  timeout: 10 * 60_000,
  retries: 0,
  reporter: [["list"], ["html", { open: "never" }]],
  use: { baseURL: `http://localhost:${APP_PORT}`, trace: "retain-on-failure" },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"] } },
    { name: "mobile", use: { ...devices["Pixel 7"] } },
  ],
  webServer: [
    {
      command: `uv run uvicorn app.api.main:app --host 127.0.0.1 --port ${API_PORT}`,
      cwd: "..",
      url: `http://127.0.0.1:${API_PORT}/health`,
      timeout: 180_000,
      reuseExistingServer: !process.env.CI,
      env: {
        LOGSIM_CORS_ORIGINS: `http://localhost:${APP_PORT}`,
        LOGSIM_PILOT_DIR: "artifacts/e2e-pilot",
        GRADIO_ANALYTICS_ENABLED: "False",
      },
    },
    {
      command: `npm run preview`,
      url: `http://localhost:${APP_PORT}`,
      timeout: 120_000,
      reuseExistingServer: !process.env.CI,
    },
  ],
});
