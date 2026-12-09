import { describe, expect, it } from "vitest"
import {
  AUTO_OPTIMUM,
  canLeaveStep,
  clampStep,
  daysBetween,
  deriveTrainParams,
  fetchIntervalForTrain,
  lookbackFromRange,
  snapTrainInterval,
  TRAIN_INTERVALS,
} from "./trainWizard"

describe("trainWizard", () => {
  it("computes days between dates", () => {
    expect(daysBetween("2024-01-01", "2024-01-31")).toBe(30)
    expect(daysBetween("", "2024-01-31")).toBeNull()
    expect(daysBetween("2024-02-01", "2024-01-01")).toBeNull()
  })

  it("maps range to lookback with floor 60", () => {
    expect(lookbackFromRange("2024-01-01", "2024-01-10")).toBe(60)
    expect(lookbackFromRange("2023-01-01", "2024-01-01")).toBe(365)
  })

  it("gates wizard steps", () => {
    expect(canLeaveStep(1, { tickers: [], lookbackDays: 900, intervalMinutes: 30 })).toBe(false)
    expect(canLeaveStep(1, { tickers: ["SBER"], lookbackDays: 900, intervalMinutes: 30 })).toBe(false)
    expect(canLeaveStep(1, { tickers: ["SBER", "GAZP"], lookbackDays: 900, intervalMinutes: 30 })).toBe(true)
    expect(canLeaveStep(2, { tickers: ["SBER"], lookbackDays: 10, intervalMinutes: 30 })).toBe(false)
    expect(canLeaveStep(2, { tickers: ["SBER"], lookbackDays: 1200, intervalMinutes: 30 })).toBe(true)
    expect(canLeaveStep(2, { tickers: ["SBER"], lookbackDays: 1200, intervalMinutes: 7 })).toBe(false)
  })

  it("clamps step and exposes auto optimum", () => {
    expect(clampStep(0)).toBe(1)
    expect(clampStep(99)).toBe(4)
    expect(clampStep(NaN)).toBe(1)
    expect(AUTO_OPTIMUM.intervalMinutes).toBe(10)
    expect(AUTO_OPTIMUM.lookbackDays).toBe(1500)
    expect(AUTO_OPTIMUM.horizon).toBe(54)
    expect(AUTO_OPTIMUM.useAlpha).toBe(true)
  })

  it("lists train intervals including 5m…12h", () => {
    expect(TRAIN_INTERVALS.map((t) => t.minutes)).toEqual([5, 10, 15, 30, 60, 120, 360, 720])
    expect(snapTrainInterval(7)).toBe(5)
    expect(snapTrainInterval(90)).toBe(60)
    expect(snapTrainInterval(720)).toBe(720)
  })

  it("picks MOEX fetch base for train bars", () => {
    expect(fetchIntervalForTrain(5)).toBe(1)
    expect(fetchIntervalForTrain(15)).toBe(1)
    expect(fetchIntervalForTrain(10)).toBe(10)
    expect(fetchIntervalForTrain(30)).toBe(10)
    expect(fetchIntervalForTrain(720)).toBe(10)
  })

  it("derives val/holdout/timesteps from lookback+interval", () => {
    const base = deriveTrainParams(1500, 10)
    expect(base.holdoutMonths).toBe(8)
    expect(base.valMonths).toBe(5)
    expect(base.timestepsScale).toBe(1)

    const short = deriveTrainParams(180, 30)
    expect(short.holdoutMonths + short.valMonths).toBeLessThanOrEqual(Math.floor((180 / 30) * 0.55))
    expect(short.holdoutMonths).toBeGreaterThanOrEqual(0)

    const fine = deriveTrainParams(1500, 5)
    expect(fine.timestepsScale).toBeGreaterThan(base.timestepsScale)

    const coarse = deriveTrainParams(1500, 720)
    expect(coarse.timestepsScale).toBeLessThan(base.timestepsScale)
  })
})
