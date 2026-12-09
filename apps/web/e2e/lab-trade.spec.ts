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

    await page.goto("/pipeline")
    await expect(page.getByTestId("lab-wizard")).toBeVisible()
    await expect(page.getByTestId("wizard-panel-1")).toBeVisible()
    await expect(page.getByTestId("ticker-picker")).toBeVisible()

    await page.getByTestId("wizard-next").click()
    await expect(page.getByTestId("wizard-panel-2")).toBeVisible()
    await page.getByTestId("time-auto").click()
    await expect(page.getByTestId("lookback-days")).toHaveValue("1500")

    await page.getByTestId("wizard-next").click()
    await expect(page.getByTestId("wizard-panel-3")).toBeVisible()
    await page.getByTestId("train-auto").click()
    await expect(page.getByTestId("vol-scale")).toBeChecked()
    await expect(page.getByTestId("start-train")).toBeEnabled()
    await expect(page.getByTestId("lab-metrics")).toContainText("Цель Sharpe 5–10")
    await page.getByRole("link", { name: "Обучение RL", exact: true }).last().click()
    await expect(page.getByTestId("rl-workspace")).toBeVisible()
  })
})

test("RL separates validation from the holdout and sends edited training parameters", async ({ page }) => {
  let requested: Record<string, unknown> | null = null
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname
    if (path === "/api/meta/rl-default") {
      return route.fulfill({ json: { ticker: "SBER", n_models: 4, lookback_days: 900 } })
    }
    if (path === "/api/models/rl/leaderboard") {
      const model = { rank: 1, run_id: "a", ticker: "SBER", agent: "PPO", val_sharpe: 1.53, sharpe: -0.5 }
      return route.fulfill({ json: {
        selection: "validation_only",
        best: model,
        models: [model],
        portfolio: { ok: true, sharpe: 1.23, ret: 0.1 },
      } })
    }
    if (path === "/api/data/tickers") return route.fulfill({ json: [{ ticker: "SBER", rows: 1000 }] })
    if (path === "/api/jobs") {
      if (route.request().method() === "POST") {
        requested = route.request().postDataJSON() as Record<string, unknown>
        return route.fulfill({ status: 201, json: { id: "j1", type: "train_rl_sweep", status: "queued", config: {} } })
      }
      return route.fulfill({ json: [] })
    }
    if (path === "/api/jobs/j1/events") {
      return route.fulfill({ contentType: "text/event-stream", body: "event: status\ndata: {\"id\":\"j1\",\"type\":\"train_rl_sweep\",\"status\":\"running\"}\n\n" })
    }
    return route.fulfill({ json: {} })
  })
  await page.goto("/rl")
  await expect(page.getByTestId("rl-leaderboard")).toContainText("1.53")
  await expect(page.getByTestId("rl-leaderboard")).toContainText("-0.50")
  await expect(page.getByTestId("rl-sharpe-target")).toHaveText("Ниже цели")
  await page.getByTestId("rl-perTicker").fill("2")
  await page.getByTestId("rl-start").click()
  await expect.poll(() => requested).toMatchObject({ type: "train_rl_sweep", config: { tickers: ["SBER"], per_ticker_models: 2 } })
  await expect(page.getByTestId("job-strip")).toContainText("Обучение RL")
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

test("mobile grouped menu reaches models, replays and providers", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname
    if (["/api/jobs", "/api/models", "/api/sims", "/api/data/tickers"].includes(path)) return route.fulfill({ json: [] })
    if (path === "/api/markets/providers") return route.fulfill({ json: { providers: [] } })
    return route.fulfill({ json: {} })
  })
  await page.goto("/rl")
  const menuButton = page.getByRole("button", { name: "Открыть меню" })
  const menu = page.getByRole("navigation", { name: "Все разделы" })
  await menuButton.click()
  await expect(menu.getByRole("group", { name: "Исследования" })).toBeVisible()
  await menu.getByRole("link", { name: "Модели", exact: true }).click()
  await expect(page).toHaveURL(/\/models$/)
  await expect(menu).toBeHidden()
  await menuButton.click()
  await menu.getByRole("link", { name: "Симуляции" }).click()
  await expect(page).toHaveURL(/\/sim$/)
  await menuButton.click()
  await menu.getByRole("link", { name: "Рынки" }).click()
  await expect(page).toHaveURL(/\/markets$/)
})

test("NoteTorch shows its own held-out report and saved equity", async ({ page }) => {
  await page.addInitScript(() => sessionStorage.setItem("traider.lab.algo", "note_torch"))
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname
    if (path === "/api/jobs") {
      return route.fulfill({ json: [{
        id: "note1", type: "train_note_torch", status: "completed", created_at: "2026-12-09T12:00:00Z", config: {},
      }] })
    }
    if (path === "/api/jobs/note1/result") {
      return route.fulfill({ json: {
        tickers: ["SBER", "LKOH"], selected_checkpoint: "behavior_cloning",
        best_val: { sharpe: 1.5, conf_thresh: 0.18, sticky_every: 72 },
        holdout: { sharpe: 0.8, ret: 0.02, max_dd: -0.07, n_days: 250, n_trades: 22 },
        teacher_holdout: { sharpe: -0.6, ret: -0.05 },
        holdout_equity_file: "holdout_equity.parquet",
        evaluation_protocol: { sharpe_target: [5, 10] },
      } })
    }
    if (path === "/api/jobs/note1/holdout-equity") {
      return route.fulfill({ json: { time: [1733666400, 1733752800, 1733839200], equity: [1, 0.99, 1.02], n: 3 } })
    }
    if (["/api/data/tickers", "/api/models"].includes(path)) return route.fulfill({ json: [] })
    return route.fulfill({ json: {} })
  })
  await page.goto("/lab")
  await expect(page.getByText("Отложенный тест NoteTorch", { exact: true })).toBeVisible()
  await expect(page.getByText("Капитал после издержек · старт 1,00", { exact: true })).toBeVisible()
  await expect(page.getByText("Выбор на валидации · Имитационное обучение", { exact: false })).toBeVisible()
  await expect(page.getByText("Базовая стратегия импульса на том же тесте", { exact: false })).toBeVisible()
  await expect(page.getByRole("button", { name: "Готовность", exact: true })).toHaveCount(0)
})
