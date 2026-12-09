import { computed, ref, shallowRef, watch } from "vue"
import { defineStore } from "pinia"
import { api } from "@/lib/api"
import type { LabQuality } from "@/lib/labQuality"
import { useJobsStore } from "@/stores/jobs"
import { DEFAULT_TOP10 } from "@/lib/labDefaults"

const DRAFT_KEY = "traider.lab.alpha.draft"

export const useLabStore = defineStore("lab", () => {
  const jobs = useJobsStore()
  const tickers = ref<string[]>([...DEFAULT_TOP10])
  const lookbackDays = ref(1500)
  const holdoutMonths = ref(12)
  const horizon = ref(54)
  const maxFolds = ref<number | null>(null)
  const volScale = ref(true)
  const quality = shallowRef<LabQuality | null>(null)
  const selectedFold = ref<string | null>(null)
  const error = ref<string | null>(null)

  const busy = computed(() => Boolean(jobs.running))
  const readiness = computed(() => quality.value?.readiness)
  const summary = computed(() => quality.value?.summary)
  const board = computed(() => quality.value?.board || [])
  const selectedRow = computed(() => board.value.find((r) => r.id === selectedFold.value) || null)

  function persistDraft() {
    try {
      localStorage.setItem(
        DRAFT_KEY,
        JSON.stringify({
          tickers: tickers.value,
          lookbackDays: lookbackDays.value,
          holdoutMonths: holdoutMonths.value,
          horizon: horizon.value,
          maxFolds: maxFolds.value,
          volScale: volScale.value,
        }),
      )
    } catch {
      /* ignore */
    }
  }

  function restoreDraft() {
    try {
      const raw = localStorage.getItem(DRAFT_KEY)
      if (!raw) return
      const d = JSON.parse(raw)
      if (Array.isArray(d.tickers)) tickers.value = d.tickers.map(String)
      if (d.lookbackDays != null) lookbackDays.value = Math.max(60, Number(d.lookbackDays))
      if (d.holdoutMonths != null) holdoutMonths.value = Math.max(0, Number(d.holdoutMonths))
      if (d.horizon != null) horizon.value = Math.max(6, Number(d.horizon))
      if (d.maxFolds != null) maxFolds.value = d.maxFolds === null ? null : Number(d.maxFolds)
      if (d.volScale != null) volScale.value = Boolean(d.volScale)
    } catch {
      /* ignore */
    }
  }

  async function loadQuality() {
    error.value = null
    try {
      quality.value = await api.labQuality()
      if (!quality.value.board?.some((row) => row.id === selectedFold.value)) {
        selectedFold.value = quality.value.board?.[0]?.id ?? null
      }
    } catch (e) {
      error.value = e instanceof Error ? e.message : String(e)
    }
  }

  function applyAutoOptimum() {
    lookbackDays.value = 1500
    holdoutMonths.value = 12
    horizon.value = 54
    volScale.value = true
    maxFolds.value = null
  }

  function walkForwardConfig() {
    const cfg: Record<string, unknown> = {
      tickers: [...tickers.value],
      lookback_days: lookbackDays.value,
      holdout_months: holdoutMonths.value,
      horizons: String(horizon.value),
      vol_scale_labels: volScale.value,
      use_meta: false,
      universe_from_screen: false,
    }
    if (maxFolds.value != null && maxFolds.value > 0) cfg.max_folds = maxFolds.value
    return cfg
  }

  async function startPipeline() {
    if (busy.value || tickers.value.length < 2) return
    await jobs.start("train_alpha_rank", {
      ...walkForwardConfig(),
      horizon: horizon.value,
      max_horizon: horizon.value,
      run_name: "alpha_rank_v3_vol",
      n_splits: 4,
      walk_forward: true,
    })
  }

  async function startWalkForward() {
    if (busy.value || tickers.value.length < 2) return
    await jobs.start("nested_wf_rank", walkForwardConfig())
  }

  watch(
    () => jobs.running?.id,
    async (id, previousId) => {
      if (!previousId || id === previousId) return
      const finished = jobs.jobs.find((job) => job.id === previousId)
      if (finished?.type !== "train_alpha_rank" && finished?.type !== "nested_wf_rank") return
      await loadQuality()
    },
  )

  watch(
    [tickers, lookbackDays, holdoutMonths, horizon, maxFolds, volScale],
    () => persistDraft(),
    { deep: true },
  )

  async function init() {
    restoreDraft()
    await loadQuality()
  }

  return {
    tickers,
    lookbackDays,
    holdoutMonths,
    horizon,
    maxFolds,
    volScale,
    quality,
    selectedFold,
    selectedRow,
    board,
    readiness,
    summary,
    error,
    busy,
    init,
    loadQuality,
    applyAutoOptimum,
    startPipeline,
    startWalkForward,
  }
})
