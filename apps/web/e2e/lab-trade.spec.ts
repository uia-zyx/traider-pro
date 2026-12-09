import { expect, test } from "@playwright/test"

test.describe("Lab wizard", () => {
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
