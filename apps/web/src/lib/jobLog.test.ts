import { describe, expect, it } from "vitest"
import { parseJobLogLine, summarizeJobLogs } from "./jobLog"

describe("jobLog", () => {
  it("humanizes JSON agent progress", () => {
    const line = JSON.stringify({
      ts: "2026-12-01T13:20:06+00:00",
      level: "INFO",
      logger: "traider.rl.sweep",
      msg: "agent 2/8 ticker=PLZL run_id=plzl_ema_24_96_20261201_01",
    })
    const p = parseJobLogLine(line)
    expect(p.text).toBe("Обучение 2/8 · PLZL")
    expect(p.progress).toEqual({ current: 2, total: 8, ticker: "PLZL" })
  })

  it("parses agent done into chart point", () => {
    const line = JSON.stringify({
      msg: "agent done run_id=plzl_ema_24_96_x_01 val_ret=0.12 val_bh=0.01 val_sharpe=1.2 test_ret=5.406 error=None",
    })
    const p = parseJobLogLine(line, 1)
    expect(p.text).toContain("Готово PLZL")
    expect(p.agentPoint?.valRet).toBeCloseTo(0.12)
    expect(p.agentPoint?.testRet).toBeCloseTo(5.406)
  })

  it("summarizes without dumping raw JSON", () => {
    const lines = [
      JSON.stringify({ msg: "agent 1/2 ticker=SBER run_id=x" }),
      JSON.stringify({
        msg: "agent done run_id=sber_ppo_x_00 val_ret=0.05 val_bh=0 val_sharpe=0.1 test_ret=0.02 error=None",
      }),
    ]
    const s = summarizeJobLogs(lines)
    expect(s.recent.every((t) => !t.includes('"logger"'))).toBe(true)
    expect(s.points).toHaveLength(1)
    expect(s.progress?.current).toBeGreaterThanOrEqual(1)
  })
})

it("plots only validation metrics when a NoteTorch checkpoint is found", () => {
  const result = parseJobLogLine("  * stage2-safe best th=0.1 ret=0.0350 sharpe=1.28 dd=-0.04 tr=20")
  expect(result.text).toContain("PPO 2 · валидация")
  expect(result.agentPoint).toMatchObject({ kind: "note", valRet: 0.035, testRet: null })
  expect(parseJobLogLine("holdout conf=0.1 ret=0.7 sharpe=10").agentPoint).toBeUndefined()
})
