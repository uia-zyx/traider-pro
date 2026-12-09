import { expect, test } from "@playwright/test"

test.describe("Lab wizard", () => {
  test("shows wizard steps screening → time → train", async ({ page }) => {
    await page.route("**/api/**", async (route) => {
      const url = route.request().url()
      if (url.includes("/api/meta/rl-default")) {
        return route.fulfill({
          json: {
            tickers: ["SBER", "LKOH"],
            per_ticker_models: 4,
            n_models: 12,
            lookback_days: 1200,
            interval_minutes: 30,
            holdout_months: 6,
            val_months: 4,
            timesteps_scale: 1,
            n_envs: 8,
            use_alpha: true,
          },
        })
      }
      if (url.includes("/api/models/rl/leaderboard")) {
        return route.fulfill({ json: { ok: true, models: [], best: null, portfolio: {} } })
      }
      if (url.includes("/api/data/tickers")) {
        return route.fulfill({
          json: [
            { ticker: "SBER", source: "backup", rows: 1000 },
            { ticker: "LKOH", source: "backup", rows: 1000 },
          ],
        })
      }
      if (url.includes("/api/live/universe")) {
        return route.fulfill({ json: { n: 1, instruments: [{ ticker: "SBER", name: "Сбер" }] } })
      }
      if (url.includes("/api/pipeline")) {
        return route.fulfill({ json: { ok: true, speculate: { tickers: [], screen: [] }, trade_tickers: [] } })
      }
      if (url.includes("/api/models")) {
        return route.fulfill({ json: [] })
      }
      if (url.includes("/api/jobs")) {
        return route.fulfill({ json: [] })
      }
      return route.fulfill({ status: 200, json: {} })
    })

    await page.goto("/lab")
    await expect(page.getByTestId("lab-wizard")).toBeVisible()
    await expect(page.getByTestId("wizard-panel-1")).toBeVisible()
    await expect(page.getByTestId("ticker-picker")).toBeVisible()

    await page.getByTestId("wizard-next").click()
    await expect(page.getByTestId("wizard-panel-2")).toBeVisible()
    await page.getByTestId("time-auto").click()
    await expect(page.getByTestId("lookback-days")).toHaveValue("1200")

    await page.getByTestId("wizard-next").click()
    await expect(page.getByTestId("wizard-panel-3")).toBeVisible()
    await page.getByTestId("train-auto").click()
    await expect(page.getByTestId("per-ticker")).toHaveValue("4")
    await expect(page.getByTestId("start-train")).toBeEnabled()
  })
})

test.describe("Trade model picker", () => {
  test("account → model workspace → propose", async ({ page }) => {
    let connected = false
    await page.route("**/api/**", async (route) => {
      const url = route.request().url()
      const method = route.request().method()
      if (url.includes("/api/models") && !url.includes("/rl/")) {
        return route.fulfill({
          json: [
            {
              id: "alpha_1",
              name: "alpha_demo",
              path: "/ckpt/alpha_demo.joblib",
              size: 1,
              mtime: 1,
              kind: "alpha",
              tickers: ["SBER", "LKOH"],
            },
          ],
        })
      }
      if (url.includes("/api/meta/rl-default")) {
        return route.fulfill({ json: { tickers: ["SBER"] } })
      }
      if (url.includes("/api/models/rl/leaderboard")) {
        return route.fulfill({ json: { models: [], best: null } })
      }
      if (url.includes("/api/live/connect") && method === "POST") {
        connected = true
        return route.fulfill({ json: { ok: true, connected: true, trading_mode: "virtual" } })
      }
      if (url.includes("/api/live/status")) {
        return route.fulfill({
          json: { connected, trading_mode: "virtual", equity: 1e6, cash: 1e6 },
        })
      }
      if (url.includes("/api/live/auto/status")) {
        return route.fulfill({ json: { running: false } })
      }
      if (url.includes("/api/live/auto/propose")) {
        return route.fulfill({
          json: {
            orders: [{ ticker: "SBER", side: "buy", quantity: 10, price: 100 }],
          },
        })
      }
      if (url.includes("/api/jobs")) return route.fulfill({ json: [] })
      return route.fulfill({ status: 200, json: {} })
    })

    await page.goto("/trade")
    await expect(page.getByTestId("trade-view")).toBeVisible()
    await expect(page.getByTestId("trade-phase-account")).toBeVisible()
    await page.getByTestId("trade-connect").click()
    await expect(page.getByTestId("trade-phase-algo")).toBeVisible()
    await page.getByTestId("trade-algo-model").click()
    await expect(page.getByTestId("trade-signal-tabs")).toBeVisible()
    await expect(page.getByTestId("trade-signal-tab-alpha")).toBeVisible()
    await page.getByTestId("trade-tab-manual").click()
    await expect(page.getByTestId("trade-tab-auto")).toBeVisible()
  })
})
