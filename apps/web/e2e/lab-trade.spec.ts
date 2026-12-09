import { expect, test } from "@playwright/test"

test.describe("Lab wizard", () => {
  test("guides from stocks and algorithm through simulation to trade", async ({ page }) => {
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
    await expect(page.getByRole("radio", { name: "LightGBM", exact: true })).toBeChecked()
    await page.getByText(/^Настройки окна/).click()
    await page.getByTestId("time-auto").click()
    await expect(page.getByTestId("lookback-days")).toHaveValue("1500")
    await expect(page.getByTestId("vol-scale")).toBeChecked()

    await page.getByTestId("wizard-next").click()
    await expect(page.getByTestId("wizard-panel-3")).toBeVisible()
    await expect(page.getByTestId("time-auto")).toBeHidden()
    await expect(page.getByTestId("start-train")).toBeEnabled()
    await expect(page.getByTestId("lab-metrics")).toContainText("Цель Sharpe 5–10")
    await page.getByTestId("wizard-next").click()
    await expect(page.getByTestId("wizard-panel-4")).toBeVisible()
    await page.getByTestId("wizard-next").click()
    await expect(page.getByTestId("wizard-panel-5")).toBeVisible()
    await expect(page.getByTestId("lab-trade-manual")).toHaveAttribute("href", "/trade?mode=manual")
    await expect(page.getByTestId("lab-trade-auto")).toBeDisabled()
    await expect(page.getByText("Сначала сохраните выбранные акции в терминал.")).toBeVisible()
  })
  test("chooses the NoteTorch report instead of a date simulation", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 })
    await page.route("**/api/**", async (route) => {
      const path = new URL(route.request().url()).pathname
      if (["/api/jobs", "/api/data/tickers", "/api/models"].includes(path)) return route.fulfill({ json: [] })
      if (path === "/api/live/universe") return route.fulfill({ json: { instruments: [] } })
      return route.fulfill({ json: {} })
    })
    await page.goto("/lab?algo=note_torch")
    await expect(page.getByTestId("wizard-step-4")).toHaveText("4. Симуляция")
    await page.getByTestId("wizard-next").click()
    await expect(page.getByRole("radio", { name: "NoteTorch", exact: true })).toBeChecked()
    await page.getByRole("button", { name: "Стандартный набор NoteTorch" }).click()
    await page.getByText(/^Настройки окна/).click()
    await expect(page.getByTestId("holdout-months")).toBeVisible()
    await expect(page.getByTestId("horizon-bars")).toBeHidden()
    await page.getByTestId("wizard-step-3").click()
    await expect(page.getByTestId("start-wf")).toBeHidden()
    await expect(page.getByTestId("start-train")).toHaveText("Обучить NoteTorch")
    await page.getByTestId("wizard-next").click()
    await expect(page.getByTestId("note-final-report")).toBeVisible()
    await expect(page.getByTestId("lab-sim-run")).toBeHidden()
  })

  test("runs a simulation, saves the trade list and passes the model ID to auto", async ({ page }) => {
    let payload: Record<string, unknown> | null = null
    let saved: Record<string, unknown> | null = null
    await page.route("**/api/**", async (route) => {
      const path = new URL(route.request().url()).pathname
      if (["/api/jobs", "/api/data/tickers", "/api/sims"].includes(path)) return route.fulfill({ json: [] })
      if (path === "/api/live/universe") return route.fulfill({ json: { instruments: [] } })
      if (path === "/api/models") return route.fulfill({ json: [{ id: "alpha-1", name: "Alpha 1", path: "alpha.joblib" }] })
      if (path === "/api/live/auto/simulate") {
        payload = route.request().postDataJSON() as Record<string, unknown>
        return route.fulfill({ json: { run_id: "sim-1", metrics: { ret: 0.1, sharpe: 0, n_trades: 0 } } })
      }
      if (path === "/api/prefs/platform" && route.request().method() === "PUT") {
        saved = route.request().postDataJSON() as Record<string, unknown>
        return route.fulfill({ json: saved })
      }
      if (path === "/api/sims/sim-1") return route.fulfill({ json: { metrics: {}, files: {} } })
      return route.fulfill({ json: {} })
    })
    await page.goto("/lab?algo=alpha")
    await page.getByTestId("wizard-step-4").click()
    await page.getByTestId("lab-sim-from").fill("2026-01-01")
    await page.getByTestId("lab-sim-to").fill("2026-03-01")
    await page.getByTestId("lab-sim-run").click()
    await expect.poll(() => payload).toMatchObject({ model: "alpha.joblib", signal: "alpha", date_from: "2026-01-01", date_to: "2026-03-01", leverage: 1 })
    await expect(page.getByTestId("wizard-panel-4")).toContainText("10.0%")
    await page.getByTestId("wizard-next").click()
    await expect(page.getByTestId("lab-trade-auto")).toBeDisabled()
    await page.getByTestId("lab-apply-pipeline").click()
    await expect.poll(() => saved).toMatchObject({ trade_tickers: expect.arrayContaining(["SBER"]) })
    await expect(page.getByTestId("lab-apply-pipeline")).toHaveText("Список сохранён")
    await expect(page.getByTestId("lab-trade-auto")).toHaveAttribute("href", "/trade?mode=auto&signal=alpha&model=alpha-1")
    await page.getByTestId("wizard-back").click()
    await page.getByRole("link", { name: "Открыть отчёт симуляции" }).click()
    await expect(page).toHaveURL(/\/sim\?id=sim-1$/)
  })

  test("imports the explicit saved ticker list once, including an empty list", async ({ page }) => {
    let prefsCalls = 0
    await page.route("**/api/**", async (route) => {
      const path = new URL(route.request().url()).pathname
      if (["/api/jobs", "/api/data/tickers"].includes(path)) return route.fulfill({ json: [] })
      if (path === "/api/live/universe") return route.fulfill({ json: { instruments: [] } })
      if (path === "/api/prefs/platform") {
        prefsCalls++
        return route.fulfill({ json: { trade_tickers: [] } })
      }
      return route.fulfill({ json: {} })
    })
    await page.goto("/lab?universe=saved")
    await expect(page.getByTestId("wizard-panel-1")).toContainText("Выбрано 0")
    await expect(page).toHaveURL(/\/lab$/)
    await page.reload()
    await expect(page.getByTestId("wizard-panel-1")).toContainText("Выбрано 0")
    expect(prefsCalls).toBe(1)
  })

})

test("RL separates validation from the holdout and sends edited training parameters", async ({ page }) => {
  let requested: Record<string, unknown> | null = null
  await page.addInitScript(() => localStorage.setItem("traider.lab.alpha.draft", JSON.stringify({ tickers: ["SBER"] })))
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
  await expect(page).toHaveURL(/\/lab\?algo=rl&step=3$/)
  await page.getByTestId("wizard-back").click()
  await page.getByRole("radio", { name: "LightGBM", exact: true }).check()
  await expect(page.getByTestId("wizard-next")).toBeDisabled()
  await page.getByRole("radio", { name: "RL", exact: true }).check()
  await page.getByTestId("wizard-next").click()
  await expect(page.getByTestId("rl-leaderboard")).toBeHidden()
  await page.getByTestId("rl-perTicker").fill("2")
  await page.getByTestId("rl-start").click()
  await expect.poll(() => requested).toMatchObject({ type: "train_rl_sweep", config: { tickers: ["SBER"], per_ticker_models: 2 } })
  await expect(page.getByTestId("job-strip")).toContainText("Обучение RL")
  await page.getByTestId("wizard-next").click()
  await expect(page.getByTestId("rl-leaderboard")).toContainText("1.53")
  await expect(page.getByTestId("rl-leaderboard")).toContainText("-0.50")
  await expect(page.getByTestId("rl-sharpe-target")).toHaveText("Ниже цели")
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
  await page.goto("/lab")
  const menuButton = page.getByRole("button", { name: "Открыть меню" })
  const menu = page.getByRole("navigation", { name: "Все разделы" })
  await menuButton.click()
  await expect(menu.getByRole("group", { name: "Исследования" })).toBeVisible()
  await expect(menu.getByRole("link", { name: "Обучение RL", exact: true })).toHaveCount(0)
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
  await page.goto("/lab?step=4")
  await expect(page.getByText("Отложенный тест NoteTorch", { exact: true })).toBeVisible()
  await expect(page.getByText("Капитал после издержек · старт 1,00", { exact: true })).toBeVisible()
  await expect(page.getByText("Выбор на валидации · Имитационное обучение", { exact: false })).toBeVisible()
  await expect(page.getByText("Базовая стратегия импульса на том же тесте", { exact: false })).toBeVisible()
  await expect(page.getByRole("button", { name: "Готовность", exact: true })).toHaveCount(0)
})

test("saved strategy list is reused by Lab without re-entering symbols", async ({ page }) => {
  let prefs = { trade_tickers: ["SBER", "LKOH"], watch_tickers: ["SBER"], virtual_cash: 100_000, default_leverage: 1 }
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname
    if (path === "/api/prefs/platform") {
      if (route.request().method() === "PUT") prefs = { ...prefs, ...route.request().postDataJSON() }
      return route.fulfill({ json: prefs })
    }
    if (path === "/api/live/universe") {
      return route.fulfill({ json: { instruments: ["SBER", "LKOH", "GAZP"].map(ticker => ({ ticker })) } })
    }
    if (["/api/data/tickers", "/api/models", "/api/jobs"].includes(path)) return route.fulfill({ json: [] })
    return route.fulfill({ json: {} })
  })
  await page.goto("/universe")
  await page.getByTestId("ticker-chip-GAZP").click()
  await page.getByTestId("universe-train").click()
  await expect(page).toHaveURL(/\/lab(?:\?|$)/)
  await expect(page.getByTestId("ticker-picker")).toBeVisible()
  expect(prefs.trade_tickers).toEqual(["SBER", "LKOH", "GAZP"])
  expect(prefs.watch_tickers).toEqual(["SBER"])
  await expect(page.getByTestId("ticker-chip-GAZP")).toHaveClass(/border-(primary|amber)/)
})
