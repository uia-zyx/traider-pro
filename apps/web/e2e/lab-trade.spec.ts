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
