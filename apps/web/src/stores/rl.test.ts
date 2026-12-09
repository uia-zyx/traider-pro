import { beforeEach, describe, expect, it, vi } from "vitest"
import { createPinia, setActivePinia } from "pinia"
import { useRlStore } from "./rl"
import { api } from "@/lib/api"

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
    simEquity: vi.fn(async () => ({ equity: [], time: [], n: 0 })),
  },
}))

vi.mock("@/stores/jobs", () => ({
  useJobsStore: () => ({
    running: null,
    start: startMock,
    refresh: vi.fn(async () => undefined),
  }),
}))

describe("useRlStore", () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    startMock.mockClear()
    sessionStorage.clear()
  })

  it("loads defaults supplied by the API", async () => {
    const rl = useRlStore()
    await rl.loadDefaults()
    expect(rl.settings.tickers).toEqual(["SBER", "LKOH", "GMKN"])
    expect(rl.settings.lookbackDays).toBe(1200)
    expect(rl.settings.intervalMinutes).toBe(30)
    expect(rl.settings.useAlpha).toBe(true)
  })

  it("startSweep posts wizard config", async () => {
    const rl = useRlStore()
    await rl.loadDefaults()
    rl.settings.tickers = ["SBER"]
    rl.settings.perTicker = 5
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

  it("restores an empty selection and prevents an incomplete run", async () => {
    sessionStorage.setItem("traider.lab.draft", JSON.stringify({ tickers: [], holdoutMonths: 5 }))
    const rl = useRlStore()
    await rl.init()
    expect(rl.settings.tickers).toEqual([])
    expect(rl.settings.holdoutMonths).toBe(5)
    await rl.startSweep()
    expect(startMock).not.toHaveBeenCalled()
  })

  it("keeps the equity from the latest selection when an older response arrives late", async () => {
    const a = { run_id: "a", sim_dir: "logs/simulations/sim_a" }
    const b = { run_id: "b", sim_dir: "logs/simulations/sim_b" }
    const eq = { equity: [100, 200], time: [1, 2], n: 2 }
    vi.mocked(api.rlLeaderboard).mockResolvedValueOnce({ models: [a, b], best: a })
    let release!: () => void
    const pending = new Promise<typeof eq>((resolve) => { release = () => resolve({ ...eq, equity: [100, 5] }) })
    vi.mocked(api.simEquity).mockReturnValueOnce(pending).mockResolvedValueOnce(eq)
    const rl = useRlStore()
    await rl.loadBoard()
    rl.select("b")
    await Promise.resolve()
    await Promise.resolve()
    release()
    await pending
    expect(api.simEquity).toHaveBeenLastCalledWith("sim_b")
    expect(rl.sleeveEquity.equity).toEqual(eq.equity)
  })

  it("loads board and selects best", async () => {
    const rl = useRlStore()
    await rl.loadBoard()
    expect(rl.board).toHaveLength(1)
    expect(rl.selected).toBe("r1")
    expect(rl.portfolio?.ret).toBe(0.2)
  })
})
