import { expect, test } from "@playwright/test"

test("runs a named NoteTorch model on the chosen tickers and shows Moscow completion time", async ({ page }) => {
  const tickers = ["LKOH", "SBER"]
  await page.addInitScript((selected) => localStorage.setItem("traider.lab.alpha.draft", JSON.stringify({ tickers: selected })), tickers)
  const old = {
    id: "note-old", type: "train_note_torch", status: "completed", created_at: "2026-10-01T10:00:00Z", finished_at: "2026-10-01T11:00:00Z",
    config: { tickers, name: "Октябрь" },
  }
  const same = { ...old, id: "note-new", type: "train_sdk", created_at: "2026-12-09T12:00:00Z" }
  const different = { ...old, id: "note-other", config: { tickers: ["PHOR", "SBER"], name: "Чужие бумаги" } }
  let submitted: Record<string, unknown> | null = null
  let otherReads = 0
  let finished = false
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname
    const completed = { ...same, config: submitted?.config, finished_at: "2026-12-09T12:42:00Z" }
    if (path === "/api/jobs") {
      if (route.request().method() === "POST") {
        submitted = route.request().postDataJSON() as Record<string, unknown>
        return route.fulfill({ status: 201, json: { ...same, config: submitted.config, status: "queued", finished_at: null } })
      }
      return route.fulfill({ json: [old, different, ...(finished ? [completed] : [])] })
    }
    if (path === "/api/jobs/note-new/events") {
      finished = true
      return route.fulfill({ contentType: "text/event-stream", body: `event: done\ndata: ${JSON.stringify(completed)}\n\n` })
    }
    if (path === "/api/jobs/note-other/result") otherReads++
    if (path === "/api/jobs/note-new/holdout-equity" || path === "/api/jobs/note-old/holdout-equity") {
      return route.fulfill({ json: { time: [1733666400, 1733752800, 1733839200], equity: [1, 0.99, 1.02], n: 3 } })
    }
    if (path === "/api/jobs/note-new/result" || path === "/api/jobs/note-old/result") {
      return route.fulfill({ json: { tickers, holdout: { sharpe: path.includes("note-new") ? 1.2 : 0.4, ret: 0.1 }, best_val: { sharpe: 0.7 }, teacher_holdout: { ret: 0.03 }, evaluation_protocol: { sharpe_target: [5, 10] }, holdout_equity_file: "holdout_equity.parquet" } })
    }
    if (path === "/api/live/universe") return route.fulfill({ json: { instruments: [] } })
    if (path === "/api/data/tickers") return route.fulfill({ json: [] })
    return route.fulfill({ json: {} })
  })
  await page.goto("/lab?step=2")
  await expect(page.getByTestId("wizard-next")).toBeDisabled()
  await page.getByRole("radio", { name: "NoteTorch", exact: true }).check()
  await page.getByTestId("wizard-next").click()
  await page.getByTestId("lab-run-name").fill("  Note · декабрь  ")
  await page.getByText("Дополнительные параметры", { exact: true }).click()
  await expect(page.getByTestId("portfolio-rl-epochs")).toHaveCount(0)
  await expect(page.getByTestId("note-holdout-months")).toHaveValue("12")
  await page.getByTestId("note-holdout-months").fill("9")
  await page.getByTestId("note-start").click()
  await expect.poll(() => submitted).toEqual({ type: "train_sdk", config: { algorithm_id: "train_note_torch", name: "Note · декабрь", parameters: { tickers, holdout_months: 9 } } })
  await expect(page.getByTestId("lab-training-status")).toContainText("Note · декабрь · Завершён 09.12.2026, 15:42 МСК")
  await page.getByTestId("wizard-next").click()
  const report = page.getByTestId("note-report")
  await expect(report).toContainText("Капитал на отложенных данных")
  await expect(report.getByTestId("lab-report-run")).toContainText("Note · декабрь · Завершён 09.12.2026, 15:42 МСК")
  await expect(report.getByRole("option", { name: "Октябрь · Завершён 01.10.2026, 14:00 МСК" })).toHaveCount(1)
  await expect(report.getByRole("option", { name: /Чужие бумаги/ })).toHaveCount(0)
  await report.getByRole("combobox", { name: "Прогон модели" }).selectOption("note-old")
  await expect(report).toContainText("0.40")
  const handoff = new URL((await report.getByTestId("lab-report-terminal").getAttribute("href"))!, "http://localhost")
  expect(handoff.pathname).toBe("/trade")
  expect(handoff.searchParams.get("mode")).toBe("manual")
  expect(handoff.searchParams.get("model")).toBe("job:note-old")
  await expect(report.getByTestId("lab-report-run")).toContainText("Октябрь · Завершён 01.10.2026, 14:00 МСК")
  expect(otherReads).toBe(0)
  await page.goto("/")
  await expect(page.getByTestId("home-training-run")).toContainText("Note · декабрь · Завершён 09.12.2026, 15:42 МСК")
})
