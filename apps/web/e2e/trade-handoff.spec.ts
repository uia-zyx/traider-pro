import { expect, test } from "@playwright/test"

test("the trade handoff opens the requested mode and retains the simulated model", async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname
    if (path === "/api/live/status") return route.fulfill({ json: { connected: true, trading_mode: "virtual" } })
    if (path === "/api/prefs/platform") return route.fulfill({ json: { trade_tickers: ["SBER", "LKOH"] } })
    if (path === "/api/models") return route.fulfill({ json: [
      { id: "alpha/previous.joblib", name: "Previous", kind: "alpha", path: "alpha/previous.joblib" },
      { id: "alpha/simulated.joblib", name: "Simulated", kind: "alpha", path: "alpha/simulated.joblib" },
    ] })
    if (path === "/api/jobs") return route.fulfill({ json: [] })
    return route.fulfill({ json: {} })
  })
  await page.goto("/trade?mode=auto&model=alpha%2Fsimulated.joblib")
  await expect(page.getByTestId("trade-auto-toggle")).toBeVisible()
  await expect(page.getByTestId("trade-model-select")).toHaveValue("alpha/simulated.joblib")

  await page.goto("/trade?mode=manual&model=alpha%2Fsimulated.joblib")
  await expect(page.getByTestId("trade-tab-manual")).toBeVisible()
  await expect(page.getByTestId("trade-auto-toggle")).toHaveCount(0)
  await expect(page.getByTestId("trade-model-select")).toHaveValue("alpha/simulated.joblib")
})
