import { expect, test } from "@playwright/test"

test("runs an installed SDK algorithm and opens a built-in trainer", async ({ page }) => {
  const baseJob = {
    id: "sdk-1",
    type: "train_sdk",
    config: { algorithm_id: "example_sdk", name: "Прогон SDK", parameters: { seed: 7 } },
    created_at: "2026-12-09T10:00:00Z",
  }
  let submitted: Record<string, unknown> | null = null
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname
    if (path === "/api/training/algorithms") return route.fulfill({ json: { algorithms: [
      { id: "train_portfolio_rl", title: "Портфельная RL‑модель", builtin: true },
      { id: "train_note_torch", title: "NoteTorch", builtin: true },
      { id: "train_cross_sectional", title: "Кросс-секционная модель", builtin: true },
      { id: "example_sdk", title: "Проверочный SDK", builtin: false },
    ] } })
    if (path === "/api/jobs") {
      if (route.request().method() === "POST") {
        submitted = route.request().postDataJSON() as Record<string, unknown>
        return route.fulfill({ status: 201, json: { ...baseJob, status: "queued" } })
      }
      return route.fulfill({ json: [] })
    }
    if (path === "/api/jobs/sdk-1/events") return route.fulfill({
      contentType: "text/event-stream",
      body: `event: log\ndata: {"line":"finished training"}\n\nevent: done\ndata: ${JSON.stringify({ ...baseJob, status: "completed", finished_at: "2026-12-09T10:08:00Z" })}\n\n`,
    })
    if (path === "/api/jobs/sdk-1/result") return route.fulfill({ json: { sharpe: 0.8, ret: 0.12, training_algorithm: { id: "example_sdk" } } })
    return route.fulfill({ json: {} })
  })
  await page.goto("/training/algorithms")
  await expect(page.getByTestId("sdk-algorithm")).toHaveValue("example_sdk")
  await page.getByTestId("sdk-parameters").fill("[]")
  await page.getByTestId("sdk-start").click()
  await expect(page.getByRole("alert")).toContainText("объект JSON")
  expect(submitted).toBeNull()
  await page.getByTestId("sdk-parameters").fill('{"seed": 7}')
  await page.getByTestId("sdk-run-name").fill("  Прогон SDK  ")
  await page.getByTestId("sdk-start").click()
  await expect.poll(() => submitted).toEqual({ type: "train_sdk", config: baseJob.config })
  await expect(page.getByTestId("sdk-run-sdk-1")).toContainText("завершено")
  await expect(page.getByTestId("sdk-run-sdk-1")).toContainText("Прогон SDK")
  await expect(page.getByTestId("sdk-run-sdk-1")).toContainText("Завершён 09.12.2026, 13:08 МСК")
  await expect(page.getByTestId("sdk-result")).toContainText("0.80")
  await expect(page.getByTestId("sdk-result")).toContainText("12.0%")
  await expect(page.getByText("NoteTorch", { exact: true })).toBeVisible()
  await expect(page.getByText("Кросс-секционная модель", { exact: true })).toHaveCount(0)
  await page.getByRole("link", { name: "Открыть в лаборатории · Портфельная RL‑модель", exact: true }).click()
  await expect(page.getByTestId("wizard-panel-1")).toBeVisible()
})
