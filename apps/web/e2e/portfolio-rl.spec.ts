import { expect, test } from "@playwright/test"

const tickers = ["SBER", "LKOH", "GMKN", "NVTK", "PLZL", "MTSS", "MOEX", "NLMK", "CHMF", "TATN", "MAGN", "ALRS", "IRAO", "SIBN", "PHOR"]

test("trains the primary strategy on at least 15 distinct stocks, reports its own test, and keeps live auto disabled", async ({ page }) => {
  await page.addInitScript((initial) => localStorage.setItem("traider.lab.alpha.draft", JSON.stringify({ tickers: initial })), tickers.slice(0, -1))
  const algorithmId = "train_portfolio_rl"
  const initialJob = {
    id: "other-universe",
    config: { algorithm_id: algorithmId, parameters: { tickers: tickers.slice(0, -1) } },
    type: "train_sdk",
    status: "completed",
    created_at: "2026-12-09T12:00:00Z",
  }
  let submitted: Record<string, unknown> | null = null
  let unrelatedReads = 0
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname
    if (path === "/api/jobs") {
      if (route.request().method() === "POST") {
        submitted = route.request().postDataJSON() as Record<string, unknown>
        return route.fulfill({ status: 201, json: { ...initialJob, id: "cross-1", status: "queued", config: submitted.config } })
      }
      return route.fulfill({ json: [initialJob] })
    }
    if (path === "/api/jobs/cross-1/events") return route.fulfill({ contentType: "text/event-stream", body: `event: done\ndata: ${JSON.stringify({ ...initialJob, id: "cross-1", finished_at: "2026-12-09T12:15:00Z", config: submitted?.config })}\n\n` })
    if (path === "/api/jobs/other-universe/result") unrelatedReads++
    if (path === "/api/jobs/cross-1/result") return route.fulfill({ json: {
      status: "rejected",
      rejection_reasons: ["При удвоенных издержках доходность не положительна"],
      protocol: { sharpe_target: [5, 10], sharpe_target_met: false },
      tickers: [...tickers].reverse(),
      holdout: { average_exposure: 0.2, invested_sessions: 42, action_counts: { cash: 3 }, sharpe: -0.5, ret: -0.013, max_dd: -0.09, n_days: 251, start: "2025-11-18", end: "2026-12-01" },
      asset_coverage: Object.fromEntries(tickers.map((ticker) => [ticker, { evaluated_rebalances: 19, invested_sessions: ticker === "SBER" ? 0 : 7, mean_weight: ticker === "SBER" ? 0 : 0.02, max_weight: ticker === "SBER" ? 0 : 0.16 }])),
      validation: { sharpe: 0.6, folds: [{ start: "2025-10-01", end: "2025-11-17", sharpe: 0.6, ret: 0.02, max_dd: -0.07, excess_ret: 0.001 }] },
      benchmarks: { cash: { sharpe: 0, ret: 0 }, buy_hold: { sharpe: -1.5, ret: -0.11 } },
      stress_test: { sharpe: -0.75 },
      equity: [{ date: "2025-11-18", equity: 1 }, { date: "2026-12-01", equity: 0.987 }],
    } })
    if (path === "/api/data/tickers") return route.fulfill({ json: tickers.map((ticker) => ({ ticker })) })
    if (path === "/api/live/universe") return route.fulfill({ json: { instruments: tickers.map((ticker) => ({ ticker })) } })
    return route.fulfill({ json: {} })
  })
  await page.goto("/lab")
  await page.getByTestId("wizard-next").click()
  await expect(page.getByTestId("lab-algo")).toContainText("Портфельная RL‑модель")
  await expect(page.getByRole("radio", { name: "LightGBM", exact: true })).toBeHidden()
  await expect(page.getByTestId("wizard-next")).toBeDisabled()
  await expect(page.getByRole("alert")).toContainText("Сейчас выбрано 14")
  await page.getByTestId("wizard-back").click()
  await page.getByTestId("ticker-paste").fill("sber, phor, PHOR")
  await page.getByTestId("ticker-paste").press("Enter")
  await expect(page.getByTestId("wizard-panel-1")).toContainText("Выбрано 15")
  await page.getByTestId("wizard-next").click()
  await page.getByTestId("wizard-next").click()
  await page.getByText("Дополнительные параметры", { exact: true }).click()
  await page.getByTestId("portfolio-rl-epochs").fill("5")
  await expect(page.getByTestId("portfolio-rl-start")).toBeDisabled()
  await page.getByTestId("portfolio-rl-epochs").fill("24")
  await page.getByTestId("lab-run-name").fill("  Проверка портфеля  ")
  await page.getByTestId("portfolio-rl-start").click()
  await expect.poll(() => submitted).toEqual({ type: "train_sdk", config: { algorithm_id: algorithmId, name: "Проверка портфеля", parameters: { tickers: [...tickers].sort(), epochs: 24 } } })
  await expect(page.getByTestId("lab-training-status")).toContainText("Проверка портфеля · Завершён 09.12.2026, 15:15 МСК")
  await page.getByTestId("wizard-next").click()
  const report = page.getByTestId("portfolio-rl-report")
  await expect(report).toContainText("-0.50")
  await expect(report.getByTestId("lab-report-run")).toContainText("Проверка портфеля · Завершён 09.12.2026, 15:15 МСК")
  await expect(report).toContainText("Проверка отклонила стратегию")
  await expect(report).toContainText("При удвоенных издержках доходность не положительна")
  await expect(report).toContainText("Цель Sharpe 5–10")
  await expect(report).toContainText("Капитал на отложенных данных")
  await expect(report).toContainText("В рынке 42 сессий")
  await report.getByText("Акции в портфеле", { exact: true }).click()
  await expect(report).toContainText("Рассмотрено 15 из 15 выбранных акций")
  await expect(report.getByTestId("portfolio-rl-assets").getByRole("rowheader", { name: "SBER", exact: true }).locator("..")).toContainText("0.0%")
  await expect(report).toContainText("Деньги 3")
  await report.getByText("Валидация и сравнение").click()
  await expect(report.getByRole("rowheader", { name: "Купить и держать" })).toBeVisible()
  await expect(report.getByRole("rowheader", { name: "2025-10-01 — 2025-11-17" })).toBeVisible()
  expect(unrelatedReads).toBe(0)
  await page.getByTestId("wizard-next").click()
  await page.getByTestId("lab-apply-pipeline").click()
  await expect(page.getByTestId("lab-apply-pipeline")).toHaveText("Список сохранён")
  await expect(page.getByTestId("lab-trade-manual")).toHaveAttribute("href", "/trade?mode=manual")
  await expect(page.getByTestId("lab-trade-auto")).toBeDisabled()
})


test("applies the MOEX preset only on request", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("traider.lab.alpha.draft", JSON.stringify({ tickers: ["SBER", "LKOH", "GAZP"] })))
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname
    if (["/api/jobs", "/api/data/tickers"].includes(path)) return route.fulfill({ json: [] })
    if (path === "/api/live/universe") return route.fulfill({ json: { instruments: [] } })
    return route.fulfill({ json: {} })
  })
  await page.goto("/lab")
  await expect(page.getByTestId("wizard-panel-1")).toContainText("Выбрано 3")
  await expect(page.getByRole("button", { name: "Набор MOEX · 22 акции" })).toBeVisible()
  await page.getByTestId("wizard-next").click()
  await expect(page.getByTestId("wizard-next")).toBeDisabled()
  await page.getByRole("button", { name: "Набор MOEX · 22 акции" }).click()
  await expect(page.getByTestId("wizard-next")).toBeEnabled()
  await page.getByTestId("wizard-next").click()
  await expect(page.getByTestId("wizard-panel-3")).toContainText("KROT")
})


test("routes the old RL URL to the new single-model trainer and keeps prior runs read-only", async ({ page }) => {
  const archived = { id: "archived-cross", type: "train_sdk", status: "completed", created_at: "2026-12-09T12:00:00Z", config: { algorithm_id: "train_cross_sectional", parameters: { tickers } } }
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname
    if (path === "/api/jobs") return route.fulfill({ json: [archived] })
    if (path === "/api/jobs/archived-cross/result") return route.fulfill({ json: { model_version: 1, tickers, holdout: { sharpe: 0.38, ret: 0.044 }, status: "rejected" } })
    if (path === "/api/data/tickers") return route.fulfill({ json: [] })
    if (path === "/api/live/universe") return route.fulfill({ json: { instruments: [] } })
    return route.fulfill({ json: {} })
  })
  await page.goto("/rl")
  await expect(page).toHaveURL(/\/lab\?algo=portfolio_rl&step=3$/)
  await expect(page.getByTestId("portfolio-rl-start")).toBeVisible()
  await page.getByTestId("wizard-next").click()
  await expect(page.getByTestId("portfolio-rl-report")).toContainText("нет завершённого прогона")
  await page.goto("/lab?algo=cross_sectional&step=4&run=archived-cross")
  await expect(page.getByTestId("portfolio-rl-report")).toContainText("Архивная версия 1")
  await expect(page.getByTestId("portfolio-rl-report")).toContainText("0.38")
  await expect(page.getByTestId("portfolio-rl-start")).toHaveCount(0)
})
