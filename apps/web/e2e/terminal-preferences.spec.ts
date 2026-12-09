import { expect, test } from "@playwright/test"

const alpha = {
  id: "alpha/rank.joblib", name: "Alpha Rank", algorithm_id: "train_alpha_rank", kind: "alpha",
  finished_at: "2026-12-09T12:00:00Z", status: "archived",
  capabilities: { manual: true, signal: true, auto: true, real_auto: false },
}
const note = {
  id: "job:note-example", name: "NoteTorch", algorithm_id: "train_note_torch", kind: "note_torch",
  finished_at: null, status: "research_candidate", tickers: ["SBER", "LKOH"],
  capabilities: { manual: false, signal: true, auto: false, real_auto: false },
  holdout: { ret: 0.1, sharpe: 0.8, max_dd: -0.02 },
}

test("Terminal uses the saved lists, exact model ID and capability controls", async ({ page }) => {
  const watch = Array.from({ length: 23 }, (_, i) => `W${i}`)
  const trade = Array.from({ length: 25 }, (_, i) => `T${i}`)
  let savedTrade = trade
  let connected = false
  let running = false
  const requests = new Map<string, Record<string, unknown>>()
  await page.route("**/api/**", async (route) => {
    const request = route.request()
    const path = new URL(request.url()).pathname
    if (path === "/api/prefs/platform") {
      return route.fulfill({ json: { watch_tickers: watch, trade_tickers: savedTrade, virtual_cash: 345_678 } })
    }
    if (path === "/api/models/catalog") return route.fulfill({ json: [alpha, note] })
    if (path === "/api/live/status") return route.fulfill({ json: { connected, trading_mode: "virtual" } })
    if (path === "/api/live/portfolio") return route.fulfill({ json: { equity: 345_678, positions: [] } })
    if (path === "/api/live/positions" || path === "/api/jobs") return route.fulfill({ json: [] })
    if (path === "/api/live/auto/status") return route.fulfill({ json: { running } })
    if (path === "/api/live/connect") {
      requests.set(path, request.postDataJSON())
      connected = true
      return route.fulfill({ json: { connected, trading_mode: "virtual" } })
    }
    if (path === "/api/live/auto/stop") {
      running = false
      return route.fulfill({ json: { running } })
    }
    if ([
      "/api/live/auto/propose", "/api/live/auto/start", "/api/live/auto/simulate", "/api/models/catalog/score",
    ].includes(path)) {
      requests.set(path, request.postDataJSON())
      if (path === "/api/live/auto/start") running = true
      return route.fulfill({ json: {
        ok: true, running, rows: [{ ticker: "SBER", score: 1, close: 100 }], targets: [], run_id: "terminal-test",
      } })
    }
    return route.fulfill({ json: {} })
  })

  await page.goto("/trade?mode=auto")
  await page.getByTestId("trade-model-select").selectOption(alpha.id)
  await page.getByTestId("trade-connect").click()
  expect(requests.get("/api/live/connect")).toMatchObject({ watch_tickers: watch, virtual_cash: 345_678 })
  await page.getByText("Целевой портфель", { exact: true }).click()
  await page.getByTestId("trade-picks-refresh").click()
  await expect.poll(() => requests.get("/api/live/auto/propose")).toMatchObject({ model_id: alpha.id, tickers: trade })
  await page.getByTestId("trade-auto-toggle").click()
  await expect.poll(() => requests.get("/api/live/auto/start")).toMatchObject({
    model_id: alpha.id, tickers: trade, weight_mode: "z_sigma", rebalance_every: 54, dry_run: true, allow_real: false,
  })
  await expect(page.getByTestId("trade-model-select")).toBeDisabled()
  await page.getByTestId("trade-auto-toggle").click()

  await page.getByText("Историческая симуляция", { exact: true }).click()
  await page.getByTestId("trade-sim-run").click()
  await expect.poll(() => requests.get("/api/live/auto/simulate")).toMatchObject({ model_id: alpha.id, tickers: trade })

  await page.getByTestId("trade-model-select").selectOption(note.id)
  await expect(page.getByTestId("trade-model-detail")).toContainText("Sharpe")
  await expect(page.getByTestId("trade-auto-unavailable")).toBeVisible()
  await expect(page.getByTestId("trade-alpha-options")).toHaveCount(0)
  await expect(page.getByTestId("trade-auto-toggle")).toHaveCount(0)

  await page.getByTestId("trade-tab-manual").click()
  await page.getByRole("button", { name: "Рассчитать сигнал" }).click()
  await expect.poll(() => requests.get("/api/models/catalog/score")).toMatchObject({
    id: note.id, tickers: ["SBER", "LKOH"],
  })
  await expect(page.getByTestId("trade-note-signals")).toContainText("Лонг")

  savedTrade = []
  await page.evaluate(() => window.dispatchEvent(new CustomEvent("traider-prefs-updated")))
  await page.getByTestId("trade-model-select").selectOption(alpha.id)
  await page.getByTestId("trade-tab-auto").click()
  await expect(page.getByText("Выберите не менее двух торговых бумаг.")).toBeVisible()
  await expect(page.getByTestId("trade-auto-toggle")).toBeDisabled()
})

test("manual order panel works with an empty model catalog", async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname
    if (path === "/api/live/status") return route.fulfill({ json: { connected: true, trading_mode: "virtual" } })
    if (path === "/api/models/catalog" || path === "/api/data/tickers" || path === "/api/jobs") {
      return route.fulfill({ json: [] })
    }
    return route.fulfill({ json: {} })
  })
  await page.goto("/trade")
  await expect(page.getByText("Заявка", { exact: true })).toBeVisible()
  await expect(page.getByTestId("trade-model-select")).toHaveValue("")
  await expect(page.getByTestId("model-advice")).toHaveCount(0)
})

test("an unapproved Alpha can only run a dry check on an existing real session", async ({ page }) => {
  const starts: Record<string, unknown>[] = []
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname
    if (path === "/api/live/status") return route.fulfill({ json: { connected: true, trading_mode: "real" } })
    if (path === "/api/models/catalog") return route.fulfill({ json: [alpha] })
    if (path === "/api/prefs/platform") return route.fulfill({ json: { trade_tickers: ["SBER", "LKOH"] } })
    if (path === "/api/live/auto/start") starts.push(route.request().postDataJSON())
    return route.fulfill({ json: {} })
  })
  await page.goto("/trade?mode=auto&model=alpha%2Frank.joblib")
  await expect(page.getByTestId("trade-dry-run")).toBeChecked()
  await expect(page.getByTestId("trade-dry-run")).toBeDisabled()
  await page.getByTestId("trade-auto-toggle").click()
  expect(starts).toEqual([expect.objectContaining({ model_id: alpha.id, dry_run: true, allow_real: false })])
})
