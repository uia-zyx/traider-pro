import { describe, expect, it } from "vitest"
import type { Job } from "@/lib/api"
import { trainingRunName, trainingRunNameError, trainingRunTime } from "./trainingRuns"

const job: Job = {
  id: "named-1", type: "train_sdk", status: "completed", created_at: "2026-12-09T12:00:00Z",
  finished_at: "2026-12-09T21:15:00Z", config: { name: "  Проверка портфеля  " },
}

describe("training run presentation", () => {
  it("prefers the trimmed name and validates the server's Unicode character limit", () => {
    expect(trainingRunName(job, "Портфельная RL‑модель")).toBe("Проверка портфеля")
    expect(trainingRunName({ ...job, config: { name: "  " } }, "NoteTorch")).toBe("NoteTorch")
    expect(trainingRunNameError(`  ${"🟦".repeat(80)}  `)).toBe("")
    expect(trainingRunNameError("🟦".repeat(81))).toContain("80")
  })

  it("distinguishes completion from creation and handles a date rollover in Moscow", () => {
    expect(trainingRunTime(job)).toBe("Завершён 10.12.2026, 00:15 МСК")
    expect(trainingRunTime({ ...job, finished_at: null })).toBe("Создан 09.12.2026, 15:00 МСК")
  })
})
