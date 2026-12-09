import { beforeEach, describe, expect, it, vi } from "vitest"
import { createPinia, setActivePinia } from "pinia"
import { useRlStore } from "./rl"
import { AUTO_OPTIMUM } from "@/lib/trainWizard"

const startMock = vi.fn(async () => undefined)

vi.mock("@/lib/api", () => ({
  api: {
    rlDefault: vi.fn(async () => ({
      tickers: ["SBER", "LKOH", "GMKN"],
      per_ticker_models: 4,
      n_models: 12,
      lookback_days: 1200,
      interval_minutes: 30,
      holdout_months: 6,
      val_months: 4,
      timesteps_scale: 1,
      n_envs: 8,
      use_alpha: true,
    })),
    rlLeaderboard: vi.fn(async () => ({
      models: [{ run_id: "r1", ticker: "SBER", agent: "ppo_bal", ret: 0.1, ok: true }],
      best: { run_id: "r1", ticker: "SBER", agent: "ppo_bal", ret: 0.1 },
      portfolio: { ret: 0.2, max_dd: -0.1 },
    })),
    listSims: vi.fn(async () => []),
    simEquity: vi.fn(async () => ({ equity: [], time: [] })),
  },
}))

vi.mock("@/stores/jobs", () => ({
  useJobsStore: () => ({
    running: null,
    start: startMock,
    clearLogs: vi.fn(),
    setError: vi.fn(),
    refresh: vi.fn(async () => undefined),
  }),
}))

describe("useRlStore", () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    startMock.mockClear()
  })

  it("loads defaults matching auto optimum", async () => {
    const rl = useRlStore()
    await rl.loadDefaults()
    expect(rl.tickers).toEqual(["SBER", "LKOH", "GMKN"])
    expect(rl.lookbackDays).toBe(AUTO_OPTIMUM.lookbackDays)
    expect(rl.intervalMinutes).toBe(AUTO_OPTIMUM.intervalMinutes)
    expect(rl.useAlpha).toBe(true)
  })

  it("startSweep posts wizard config", async () => {
    const rl = useRlStore()
    await rl.loadDefaults()
    rl.tickers = ["SBER"]
    rl.perTicker = 5
    await rl.startSweep()
    expect(startMock).toHaveBeenCalledOnce()
    expect(startMock).toHaveBeenCalledWith(
      "train_rl_sweep",
      expect.objectContaining({
        tickers: ["SBER"],
        per_ticker_models: 5,
        lookback_days: 1200,
        interval_minutes: 30,
      }),
    )
  })

  it("loads board and selects best", async () => {
    const rl = useRlStore()
    await rl.loadBoard()
    expect(rl.board).toHaveLength(1)
    expect(rl.selected).toBe("r1")
    expect(rl.portfolioRet).toBe(0.2)
  })
})
