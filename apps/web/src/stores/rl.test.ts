import { beforeEach, describe, expect, it, vi } from "vitest"
import { createPinia, setActivePinia } from "pinia"
import { api } from "@/lib/api"
import { useRlStore } from "./rl"

vi.mock("@/lib/api", () => ({ api: { rlDefault: vi.fn() } }))

describe("terminal ticker fallback", () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    sessionStorage.clear()
    vi.mocked(api.rlDefault).mockReset()
  })

  it("keeps a previously saved list, including an explicit empty one", async () => {
    vi.mocked(api.rlDefault).mockResolvedValue({ tickers: ["LKOH"] })
    sessionStorage.setItem("traider.lab.draft", JSON.stringify({ tickers: [] }))
    const store = useRlStore()
    await store.init()
    expect(store.settings.tickers).toEqual([])
  })

  it("loads terminal fallback defaults once", async () => {
    vi.mocked(api.rlDefault).mockResolvedValue({ tickers: ["lkoh"] })
    const store = useRlStore()
    await Promise.all([store.init(), store.init()])
    expect(api.rlDefault).toHaveBeenCalledOnce()
    expect(store.settings.tickers).toEqual(["LKOH"])
  })
})
