import { computed, ref, shallowRef, watch } from "vue"
import { defineStore } from "pinia"
import { api } from "@/lib/api"
import { snapTrainInterval } from "@/lib/trainWizard"
import { useJobsStore } from "@/stores/jobs"

export type BoardRow = {
  rank?: number
  run_id?: string
  ticker?: string
  agent?: string
  algo?: string
  policy?: string
  ret?: number | null
  ann_ret?: number | null
  max_dd?: number | null
  sharpe?: number | null
  n_trades?: number | null
  sim_dir?: string | null
  ok?: boolean
}

export const useRlStore = defineStore("rl", () => {
  const jobs = useJobsStore()

  const defaults = shallowRef<Record<string, unknown>>({})
  const tickers = ref<string[]>([])
  const perTicker = ref(3)
  /** Editable training characterization (from rl-default, overridable in Lab). */
  const lookbackDays = ref(900)
  const intervalMinutes = ref(60)
  const holdoutMonths = ref(6)
  const valMonths = ref(3)
  const timestepsScale = ref(1.0)
  const nEnvs = ref(8)
  const useAlpha = ref(true)
  const nModels = ref(10)
  const board = shallowRef<BoardRow[]>([])
  const best = shallowRef<BoardRow | null>(null)
  const portfolioRet = ref<number | null>(null)
  const portfolioDd = ref<number | null>(null)
  const portfolioAnnRet = ref<number | null>(null)
  const portfolioNDays = ref<number | null>(null)
  const portfolioOutDir = ref("")
  const selected = ref("")
  const equity = shallowRef<number[]>([])
  const times = shallowRef<number[]>([])
  const error = ref("")
  let loaded = false

  const selectedRow = computed(
    () => board.value.find((r) => r.run_id === selected.value) || best.value,
  )
  const busy = computed(() => Boolean(jobs.running))

  const periodDays = computed(() => {
    const t = times.value
    if (t.length >= 2) {
      return Math.max(1, Math.round((t[t.length - 1]! - t[0]!) / 86400))
    }
    return portfolioNDays.value
  })

  async function loadDefaults() {
    try {
      const d = await api.rlDefault()
      defaults.value = d as Record<string, unknown>
      if (Array.isArray(d.tickers) && d.tickers.length) {
        tickers.value = d.tickers.map((t: string) => String(t).toUpperCase())
      } else if (d.ticker) {
        tickers.value = [String(d.ticker).toUpperCase()]
      }
      if (d.per_ticker_models) perTicker.value = Math.max(1, Number(d.per_ticker_models))
      if (d.n_models != null) nModels.value = Math.max(1, Number(d.n_models))
      if (d.lookback_days != null) lookbackDays.value = Math.max(60, Number(d.lookback_days))
      if (d.interval_minutes != null) {
        intervalMinutes.value = snapTrainInterval(Number(d.interval_minutes))
      }
      if (d.holdout_months != null) holdoutMonths.value = Math.max(0, Number(d.holdout_months))
      if (d.val_months != null) valMonths.value = Math.max(0, Number(d.val_months))
      if (d.timesteps_scale != null) timestepsScale.value = Math.max(0.05, Number(d.timesteps_scale))
      if (d.n_envs != null) nEnvs.value = Math.max(1, Number(d.n_envs))
      if (typeof d.use_alpha === "boolean") useAlpha.value = d.use_alpha
    } catch {
      /* API defaults unavailable */
    }
  }

  async function loadEquity() {
    equity.value = []
    times.value = []
    try {
      const sims = await api.listSims()
      // Prefer portfolio equity for the header period, else selected sleeve.
      const portName = portfolioOutDir.value
        ? String(portfolioOutDir.value).split(/[/\\]/).filter(Boolean).pop()
        : ""
      const row = selectedRow.value
      const sleeveName = String(row?.sim_dir || "").split(/[/\\]/).filter(Boolean).pop()
      const hit =
        (portName && sims.find((s) => s.id === portName || s.id.includes(portName))) ||
        sims.find(
          (s) =>
            s.id === sleeveName ||
            (row?.run_id ? s.id.includes(String(row.run_id)) : false),
        )
      if (!hit) return
      const eq = await api.simEquity(hit.id)
      equity.value = eq.equity || []
      times.value = eq.time || []
    } catch {
      /* no equity yet */
    }
  }

  async function loadBoard() {
    error.value = ""
    try {
      const lb = await api.rlLeaderboard()
      board.value = (lb.models || []) as BoardRow[]
      best.value = (lb.best || null) as BoardRow | null
      const port = lb.portfolio || {}
      portfolioRet.value = port.ret ?? null
      portfolioDd.value = port.max_dd ?? null
      portfolioAnnRet.value = port.ann_ret ?? null
      portfolioNDays.value = port.n_days ?? null
      portfolioOutDir.value = String(port.out_dir || "")
      if (!selected.value && best.value?.run_id) selected.value = String(best.value.run_id)
      await loadEquity()
    } catch (e) {
      error.value = e instanceof Error ? e.message : String(e)
    }
  }

  const LAB_DRAFT_KEY = "traider.lab.draft"

  function persistDraft() {
    try {
      sessionStorage.setItem(
        LAB_DRAFT_KEY,
        JSON.stringify({
          tickers: tickers.value,
          perTicker: perTicker.value,
          lookbackDays: lookbackDays.value,
          intervalMinutes: intervalMinutes.value,
          holdoutMonths: holdoutMonths.value,
          valMonths: valMonths.value,
          timestepsScale: timestepsScale.value,
          nEnvs: nEnvs.value,
          useAlpha: useAlpha.value,
          nModels: nModels.value,
          selected: selected.value,
        }),
      )
    } catch {
      /* ignore quota / private mode */
    }
  }

  function restoreDraft() {
    try {
      const raw = sessionStorage.getItem(LAB_DRAFT_KEY)
      if (!raw) return
      const d = JSON.parse(raw) as Record<string, unknown>
      if (Array.isArray(d.tickers) && d.tickers.length) {
        tickers.value = d.tickers.map((t) => String(t).toUpperCase())
      }
      if (d.perTicker != null) perTicker.value = Math.max(1, Number(d.perTicker))
      if (d.lookbackDays != null) lookbackDays.value = Math.max(60, Number(d.lookbackDays))
      if (d.intervalMinutes != null) {
        intervalMinutes.value = snapTrainInterval(Number(d.intervalMinutes))
      }
      if (d.holdoutMonths != null) holdoutMonths.value = Math.max(0, Number(d.holdoutMonths))
      if (d.valMonths != null) valMonths.value = Math.max(0, Number(d.valMonths))
      if (d.timestepsScale != null) timestepsScale.value = Math.max(0.05, Number(d.timestepsScale))
      if (d.nEnvs != null) nEnvs.value = Math.max(1, Number(d.nEnvs))
      if (typeof d.useAlpha === "boolean") useAlpha.value = d.useAlpha
      if (d.nModels != null) nModels.value = Math.max(1, Number(d.nModels))
      if (d.selected) selected.value = String(d.selected)
    } catch {
      /* ignore */
    }
  }

  async function init() {
    if (loaded) return
    loaded = true
    await loadDefaults()
    restoreDraft()
    await loadBoard()
    // Re-attach SSE to a still-running sweep so refresh doesn't wipe training UI.
    const resumed = await jobs.resume().catch(() => null)
    if (resumed) {
      // Board may still be mid-write; keep polling lightly via existing watch on job done.
    }
  }

  function select(id: string) {
    selected.value = id
  }

  async function startSweep() {
    if (busy.value) return
    jobs.clearLogs()
    await jobs.start("train_rl_sweep", {
      ...defaults.value,
      tickers: tickers.value,
      n_models: nModels.value,
      per_ticker_models: perTicker.value,
      lookback_days: lookbackDays.value,
      interval_minutes: intervalMinutes.value,
      holdout_months: holdoutMonths.value,
      val_months: valMonths.value,
      timesteps_scale: timestepsScale.value,
      n_envs: nEnvs.value,
      use_alpha: useAlpha.value,
    })
  }

  async function backtestSelected() {
    if (busy.value) return
    const row = selectedRow.value
    if (!row?.policy) {
      jobs.setError("Нет модели — сначала обучение")
      return
    }
    jobs.clearLogs()
    await jobs.start("backtest_rl", {
      ticker: row.ticker || tickers.value[0],
      model: row.policy,
    })
  }

  const squeezeBusy = ref(false)
  const squeezeResult = shallowRef<Record<string, unknown> | null>(null)

  async function squeezeJuice() {
    squeezeBusy.value = true
    error.value = ""
    try {
      const out = await api.rlSqueeze()
      squeezeResult.value = out as Record<string, unknown>
      await loadBoard()
      // Follow-up offline backtest on best policy when idle
      const bestPolicy =
        (out.best as { policy?: string } | null | undefined)?.policy ||
        (best.value as BoardRow | null)?.policy
      if (bestPolicy && !busy.value) {
        jobs.clearLogs()
        await jobs.start("backtest_rl", {
          ticker: (out.best as { ticker?: string } | null)?.ticker || tickers.value[0],
          model: bestPolicy,
        })
      }
      return out
    } catch (e) {
      error.value = e instanceof Error ? e.message : String(e)
      return null
    } finally {
      squeezeBusy.value = false
    }
  }

  watch(
    () => jobs.running?.status,
    (status, prev) => {
      if ((prev === "running" || prev === "queued") && status == null) {
        void loadBoard()
        const finished = jobs.active
        if (
          finished?.status === "completed" &&
          (finished.type === "train_rl" || finished.type === "train_rl_sweep")
        ) {
          void api
            .rlSqueeze()
            .then((out) => {
              squeezeResult.value = out as Record<string, unknown>
            })
            .catch(() => {
              /* server already squeezed on complete */
            })
        }
      }
    },
  )
  watch(selected, () => {
    persistDraft()
    void loadEquity()
  })
  watch(
    [
      tickers,
      perTicker,
      lookbackDays,
      intervalMinutes,
      holdoutMonths,
      valMonths,
      timestepsScale,
      nEnvs,
      useAlpha,
      nModels,
    ],
    () => persistDraft(),
    { deep: true },
  )

  return {
    defaults,
    tickers,
    perTicker,
    lookbackDays,
    intervalMinutes,
    holdoutMonths,
    valMonths,
    timestepsScale,
    nEnvs,
    useAlpha,
    nModels,
    board,
    best,
    portfolioRet,
    portfolioDd,
    portfolioAnnRet,
    portfolioNDays,
    portfolioOutDir,
    periodDays,
    selected,
    selectedRow,
    equity,
    times,
    error,
    busy,
    init,
    loadBoard,
    loadDefaults,
    select,
    startSweep,
    backtestSelected,
    squeezeBusy,
    squeezeResult,
    squeezeJuice,
  }
})
