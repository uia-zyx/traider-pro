import { ref } from "vue"
import { defineStore } from "pinia"
import { api } from "@/lib/api"

const DRAFT_KEY = "traider.lab.draft"

/** Read the older terminal fallback without loading or starting archived trainers. */
export const useRlStore = defineStore("rl", () => {
  const settings = ref({ tickers: ["SBER"] })
  let initialLoad: Promise<void> | undefined

  function init() {
    initialLoad ??= (async () => {
      try {
        const defaults = await api.rlDefault()
        const tickers = defaults.tickers?.length ? defaults.tickers : defaults.ticker ? [defaults.ticker] : null
        if (tickers) settings.value.tickers = tickers.map((ticker) => ticker.toUpperCase())
      } catch {
        /* Keep the fallback when the archived settings endpoint is unavailable. */
      }
      try {
        const raw = sessionStorage.getItem(DRAFT_KEY)
        if (!raw) return
        const draft = JSON.parse(raw)
        if (Array.isArray(draft.tickers)) settings.value.tickers = draft.tickers.map(String)
      } catch {
        /* Storage can be unavailable in private sessions. */
      }
    })()
    return initialLoad
  }

  return { settings, init }
})
