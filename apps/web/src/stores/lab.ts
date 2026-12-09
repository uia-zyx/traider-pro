import { ref, watch } from "vue"
import { defineStore } from "pinia"
import { DEFAULT_TOP10 } from "@/lib/labDefaults"

const DRAFT_KEY = "traider.lab.alpha.draft"

export const useLabStore = defineStore("lab", () => {
  const tickers = ref<string[]>([...DEFAULT_TOP10])

  function init() {
    try {
      const raw = localStorage.getItem(DRAFT_KEY)
      if (!raw) return
      const draft = JSON.parse(raw)
      if (Array.isArray(draft.tickers)) tickers.value = draft.tickers.map(String)
    } catch {
      /* Storage can be unavailable in private sessions. */
    }
  }

  watch(tickers, (list) => {
    try {
      localStorage.setItem(DRAFT_KEY, JSON.stringify({ tickers: list }))
    } catch {
      /* Storage can be unavailable in private sessions. */
    }
  }, { deep: true })

  return { tickers, init }
})
