import { expect, test } from "@playwright/test"

test("Terminal uses the saved lists and keeps NoteTorch diagnostic", async ({ page }) => {
  const watch = Array.from({ length: 23 }, (_, i) => `W${i}`)
  const trade = Array.from({ length: 25 }, (_, i) => `T${i}`)
  let savedTrade = trade
  let connected = false
  const requests = new Map<string, Record<string, unknown>>()
  await page.route("**/api/**", async (route) => {
    const request = route.request()
    const path = new URL(request.url()).pathname
    if (path === "/api/prefs/platform") {
      return route.fulfill({ json: {
        watch_tickers: watch, trade_tickers: savedTrade, virtual_cash: 345_678, default_signal: "alpha",
      } })
    }
    if (path === "/api/models") {
      return route.fulfill({ json: [
        { id: "alpha", name: "Alpha", path: "alpha.joblib", kind: "alpha", tickers: ["SBER", "LKOH"] },
      ] })
    }
    if (path === "/api/live/status") return route.fulfill({ json: { connected, trading_mode: "virtual" } })
    if (path === "/api/live/portfolio") return route.fulfill({ json: { equity: 345_678, positions: [] } })
    if (path === "/api/live/positions" || path === "/api/jobs") return route.fulfill({ json: [] })
    if (path === "/api/live/auto/status") return route.fulfill({ json: { running: false } })
    if (["/api/live/connect", "/api/live/auto/propose", "/api/live/auto/start", "/api/live/auto/simulate",
         "/api/live/auto/score"].includes(path)) {
      requests.set(path, request.postDataJSON())
      if (path === "/api/live/connect") connected = true
      return route.fulfill({ json: {
        ok: true, rows: [{ ticker: "T0", score: 0.0, close: 100 }], targets: [], run_id: "terminal-test",
      } })
    }
    return route.fulfill({ json: {} })
  })

  await page.goto("/trade")
  await page.getByTestId("trade-connect").click()
  expect(requests.get("/api/live/connect")).toMatchObject({ watch_tickers: watch, virtual_cash: 345_678 })
  await page.getByTestId("trade-algo-model").click()
  await page.getByTestId("trade-picks-refresh").click()
  await expect.poll(() => requests.get("/api/live/auto/propose")).toMatchObject({ tickers: trade })
  await page.getByTestId("trade-tab-auto").click()
  await page.getByTestId("trade-auto-toggle").click()
  await expect.poll(() => requests.get("/api/live/auto/start")).toMatchObject({
    tickers: trade, weight_mode: "z_sigma", rebalance_every: 54,
  })
  await page.getByTestId("trade-sim-run").click()
  await expect.poll(() => requests.get("/api/live/auto/simulate")).toMatchObject({ tickers: trade })

  await page.getByTestId("trade-signal-tab-note_torch").click()
  await expect(page.getByTestId("trade-note-diagnostics")).toBeVisible()
  await expect(page.getByTestId("trade-tab-auto")).toHaveCount(0)
  await expect(page.getByTestId("trade-sim-run")).toHaveCount(0)
  await expect.poll(() => requests.get("/api/live/auto/score")).toMatchObject({ tickers: trade, signal: "note_torch" })

  savedTrade = []
  await page.evaluate(() => window.dispatchEvent(new CustomEvent("traider-prefs-updated")))
  await page.getByTestId("trade-signal-tab-alpha").click()
  await expect(page.getByTestId("trade-picks")).toContainText("не менее двух")
  await expect(page.getByTestId("trade-picks-refresh")).toBeDisabled()
  await page.getByTestId("trade-tab-auto").click()
  await expect(page.getByTestId("trade-auto-toggle")).toBeDisabled()
  await expect(page.getByTestId("trade-sim-run")).toBeDisabled()
})
