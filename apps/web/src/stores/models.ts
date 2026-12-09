import { computed, ref, shallowRef } from "vue"
import { defineStore } from "pinia"
import { api, type ModelInfo } from "@/lib/api"

const KEY = "traider_trade_model"

export const useModelsStore = defineStore("models", () => {
  const models = shallowRef<ModelInfo[]>([])
  const selectedId = ref(localStorage.getItem(KEY) || "")

  const selected = computed(
    () => models.value.find((m) => m.id === selectedId.value) ?? models.value[0] ?? null,
  )

  const alphaModels = computed(() => models.value.filter((m) => m.kind !== "rl"))
  const rlModels = computed(() => models.value.filter((m) => m.kind === "rl"))

  function holdoutAuc(m?: ModelInfo | null) {
    const n = Number((m?.holdout as Record<string, unknown> | undefined)?.auc)
    return Number.isFinite(n) ? n : undefined
  }

  async function load(kind?: string) {
    try {
      models.value = await api.listModels(kind)
      if (selectedId.value && !models.value.some((m) => m.id === selectedId.value)) {
        // keep id; may appear after filter change
      }
    } catch {
      models.value = []
    }
  }

  function pick(id: string) {
    selectedId.value = id
    localStorage.setItem(KEY, id)
  }

  return {
    models,
    selectedId,
    selected,
    alphaModels,
    rlModels,
    load,
    pick,
    holdoutAuc,
  }
})
