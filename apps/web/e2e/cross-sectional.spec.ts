import { expect, test } from "@playwright/test"

const tickers = ["SBER", "LKOH", "GMKN", "NVTK", "PLZL", "MTSS", "MOEX", "NLMK", "CHMF", "TATN", "MAGN", "ALRS", "IRAO", "SIBN", "PHOR"]

test("trains the primary strategy on at least 15 distinct stocks, reports its own test, and keeps live auto disabled", async ({ page }) => {
  await page.addInitScript((initial) => localStorage.setItem("traider.lab.alpha.draft", JSON.stringify({ tickers: initial })), tickers.slice(0, -1))
  const algorithmId = "train_cross_sectional"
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
    if (path === "/api/jobs/cross-1/events") return route.fulfill({ contentType: "text/event-stream", body: `event: done\ndata: ${JSON.stringify({ ...initialJob, id: "cross-1", config: submitted?.config })}\n\n` })
    if (path === "/api/jobs/other-universe/result") unrelatedReads++
    if (path === "/api/jobs/cross-1/result") return route.fulfill({ json: {
      status: "rejected",
      rejection_reasons: ["При удвоенных издержках доходность не положительна"],
      protocol: { sharpe_target: [5, 10], sharpe_target_met: false },
      tickers: [...tickers].reverse(),
      holdout: { sharpe: -0.5, ret: -0.013, max_dd: -0.09, n_days: 251, start: "2025-11-18", end: "2026-12-01" },
      validation: { sharpe: 0.6 },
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
  await expect(page.getByRole("radio", { name: "Кросс-секционная модель", exact: true })).toBeChecked()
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
  await page.getByTestId("cross-sectional-epochs").fill("5")
  await expect(page.getByTestId("cross-sectional-start")).toBeDisabled()
  await page.getByTestId("cross-sectional-epochs").fill("24")
  await page.getByTestId("cross-sectional-start").click()
  await expect.poll(() => submitted).toEqual({ type: "train_sdk", config: { algorithm_id: algorithmId, parameters: { tickers: [...tickers].sort(), epochs: 24 } } })
  await page.getByTestId("wizard-next").click()
  const report = page.getByTestId("cross-sectional-report")
  await expect(report).toContainText("-0.50")
  await expect(report).toContainText("Проверка отклонила стратегию")
  await expect(report).toContainText("При удвоенных издержках доходность не положительна")
  await expect(report).toContainText("Цель Sharpe 5–10")
  await expect(report).toContainText("Капитал на отложенных данных")
  await report.getByText("Валидация и сравнение").click()
  await expect(report.getByRole("rowheader", { name: "Купить и держать" })).toBeVisible()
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
