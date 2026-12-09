import { expect, test } from "@playwright/test"

test("the trade handoff retains the catalog model across modes and rejects a stale link", async ({ page }) => {
  const calls: string[] = []
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname
    calls.push(path)
    if (path === "/api/live/status") return route.fulfill({ json: { connected: true, trading_mode: "virtual" } })
    if (path === "/api/prefs/platform") return route.fulfill({ json: { trade_tickers: ["SBER", "LKOH"] } })
    if (path === "/api/models/catalog") {
      const flags = {
        algorithm_id: "train_alpha_rank", kind: "alpha", finished_at: "2026-12-09T12:00:00Z",
        status: "validated", capabilities: { manual: true, auto: true, signal: true, real_auto: false },
      }
      return route.fulfill({ json: [
        { ...flags, id: "alpha/previous.joblib", name: "Previous" },
        { ...flags, id: "alpha/simulated.joblib", name: "Simulated" },
      ] })
    }
    if (path === "/api/jobs") return route.fulfill({ json: [] })
    return route.fulfill({ json: {} })
  })
  await page.goto("/trade?mode=auto&model=alpha%2Fsimulated.joblib")
  await expect(page.getByTestId("trade-auto-toggle")).toBeEnabled()
  await expect(page.getByTestId("trade-model-select")).toHaveValue("alpha/simulated.joblib")

  await page.getByTestId("trade-tab-manual").click()
  await expect(page).toHaveURL(/mode=manual.*simulated\.joblib/)
  await expect(page.getByTestId("trade-auto-toggle")).toHaveCount(0)
  await expect(page.getByTestId("trade-model-select")).toHaveValue("alpha/simulated.joblib")

  await page.goto("/trade?mode=auto")
  await expect(page.getByTestId("trade-model-select")).toHaveValue("alpha/simulated.joblib")

  await page.goto("/trade?mode=auto&model=alpha%2Fremoved.joblib")
  await expect(page.getByTestId("trade-model-stale")).toBeVisible()
  await expect(page.getByTestId("trade-model-select")).toHaveValue("")
  await expect(page.getByTestId("trade-auto-toggle")).toHaveCount(0)
  await page.goto("/trade")
  await expect(page.getByTestId("trade-model-select")).toHaveValue("alpha/simulated.joblib")
  await page.getByTestId("trade-model-select").selectOption("")
  await page.goto("/trade?mode=auto")
  await expect(page.getByTestId("trade-model-select")).toHaveValue("")
  expect(calls).not.toContain("/api/live/auto/start")
})
