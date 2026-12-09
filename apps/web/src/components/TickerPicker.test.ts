import { describe, expect, it, vi, beforeEach } from "vitest"
import { mount, flushPromises } from "@vue/test-utils"
import { defineComponent, nextTick, ref } from "vue"
import TickerPicker from "./TickerPicker.vue"

vi.mock("@/lib/api", () => ({
  api: {
    listTickers: vi.fn(async () => [
      { ticker: "SBER", source: "backup", rows: 100 },
      { ticker: "LKOH", source: "backup", rows: 100 },
    ]),
    liveUniverse: vi.fn(async () => ({
      n: 3,
      instruments: [
        { ticker: "SBER", name: "Сбер" },
        { ticker: "LKOH", name: "Лукойл" },
        { ticker: "NVTK", name: "Новатэк" },
      ],
    })),
    fetchTickers: vi.fn(async () => ({
      results: [{ ticker: "NVTK", ok: true, rows: 10 }],
    })),
  },
}))

function mountPicker(selected: string[] = []) {
  const Host = defineComponent({
    components: { TickerPicker },
    setup() {
      const tickers = ref([...selected])
      return { tickers }
    },
    template: `<TickerPicker v-model="tickers" :auto-defaults="false" :auto-fetch="false" />`,
  })
  return mount(Host)
}

describe("TickerPicker", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("loads MOEX universe on mount without selection cap", async () => {
    const { api } = await import("@/lib/api")
    const wrapper = mountPicker([])
    await flushPromises()
    expect(api.liveUniverse).toHaveBeenCalledWith(
      expect.objectContaining({ force: false, limit: 10000 }),
    )
    expect(wrapper.find('[data-testid="ticker-picker"]').exists()).toBe(true)
    expect(wrapper.find('[data-testid="ticker-chip-NVTK"]').exists()).toBe(true)
  })

  it("toggles selection without max limit", async () => {
    const wrapper = mountPicker([])
    await flushPromises()
    await wrapper.get('[data-testid="ticker-chip-SBER"]').trigger("click")
    await wrapper.get('[data-testid="ticker-chip-NVTK"]').trigger("click")
    await nextTick()
    const host = wrapper.vm as unknown as { tickers: string[] }
    expect(host.tickers).toEqual(expect.arrayContaining(["SBER", "NVTK"]))
  })

  it("searches universe on query", async () => {
    const { api } = await import("@/lib/api")
    const wrapper = mountPicker([])
    await flushPromises()
    await wrapper.get('[data-testid="ticker-search"]').setValue("NV")
    await flushPromises()
    expect(api.liveUniverse).toHaveBeenCalled()
    expect(wrapper.find('[data-testid="ticker-chip-NVTK"]').exists()).toBe(true)
  })
})

it("adds an arbitrary list including symbols outside the loaded catalog", async () => {
  const wrapper = mountPicker(["SBER"])
  await flushPromises()
  const names = Array.from({ length: 41 }, (_, index) => `STOCK${index + 1}`)
  await wrapper.get('[data-testid="ticker-paste"]').setValue(["SBER", ...names].join(", "))
  await wrapper.get('[data-testid="ticker-paste"]').trigger("keydown.enter")
  expect((wrapper.vm as unknown as { tickers: string[] }).tickers).toEqual(["SBER", ...names])
})
