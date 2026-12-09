import { beforeEach, describe, expect, it, vi } from "vitest"
import { createPinia, setActivePinia } from "pinia"
import { useModelsStore } from "./models"

vi.mock("@/lib/api", () => ({
  api: {
    listModels: vi.fn(async () => [
      {
        id: "alpha_1",
        name: "alpha_demo",
        path: "/ckpt/a.joblib",
        size: 1,
        mtime: 1,
        kind: "alpha",
        tickers: ["SBER"],
        holdout: { auc: 0.71 },
      },
      {
        id: "rl_1",
        name: "ppo_bal",
        path: "/ckpt/rl/x.zip",
        size: 1,
        mtime: 2,
        kind: "rl",
        tickers: ["LKOH"],
      },
    ]),
  },
}))

describe("useModelsStore", () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    localStorage.clear()
  })

  it("loads models and splits alpha/rl", async () => {
    const store = useModelsStore()
    await store.load()
    expect(store.models).toHaveLength(2)
    expect(store.alphaModels).toHaveLength(1)
    expect(store.rlModels).toHaveLength(1)
    expect(store.selected?.id).toBe("alpha_1")
  })

  it("persists pick to localStorage", async () => {
    const store = useModelsStore()
    await store.load()
    store.pick("rl_1")
    expect(store.selectedId).toBe("rl_1")
    expect(localStorage.getItem("traider_trade_model")).toBe("rl_1")
    expect(store.holdoutAuc(store.alphaModels[0])).toBeCloseTo(0.71)
  })
})
