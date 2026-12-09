import { computed, ref, shallowRef, watch } from "vue"
import { defineStore } from "pinia"
import { api, type RlLeaderboard, type RlRow } from "@/lib/api"
import { snapTrainInterval } from "@/lib/trainWizard"
import { useJobsStore } from "@/stores/jobs"

const DRAFT_KEY = "traider.lab.draft"
const RL_JOB_TYPES = new Set(["train_rl", "train_rl_sweep", "backtest_rl"])

const defaultSettings = {
  tickers: ["SBER"],
  perTicker: 3,
  lookbackDays: 900,
  intervalMinutes: 60,
  holdoutMonths: 12,
  valMonths: 3,
  timestepsScale: 1,
  nEnvs: 2,
  useAlpha: true,
  feePercent: 0.03,
  slippagePercent: 0.01,
  borrowPercent: 20,
  shortPercent: 10,
}

const emptyEquity = () => ({ equity: [] as number[], time: [] as number[], n: 0 })
const simId = (path?: string | null) => path?.split(/[/\\]/).filter(Boolean).pop()

export const useRlStore = defineStore("rl", () => {
  const jobs = useJobsStore()
  const settings = ref({ ...defaultSettings, tickers: [...defaultSettings.tickers] })
  const leaderboard = shallowRef<RlLeaderboard | null>(null)
  const selected = ref("")
  const portfolioEquity = shallowRef(emptyEquity())
  const sleeveEquity = shallowRef(emptyEquity())
  const boardLoading = ref(false)
  const sleeveLoading = ref(false)
  const starting = ref(false)
  const boardError = ref("")
  const settingsError = ref("")
  const sleeveError = ref("")
  const portfolioError = ref("")
  let boardRequest = 0
  let sleeveRequest = 0
  let initialLoad: Promise<void> | undefined
  let restoring = false

  const board = computed(() => leaderboard.value?.models ?? [])
  const best = computed(() => leaderboard.value?.best ?? null)
  const portfolio = computed(() => leaderboard.value?.portfolio ?? null)
  const selectedRow = computed(() => board.value.find((row) => row.run_id === selected.value) ?? null)
  const busy = computed(() => starting.value || Boolean(jobs.running))
  const validationError = computed(() => {
    const s = settings.value
    if (!s.tickers.length) return "Выберите хотя бы один тикер."
    if (!Number.isInteger(s.lookbackDays) || s.lookbackDays < 60) return "Укажите от 60 дней истории."
    if (![s.valMonths, s.holdoutMonths].every((n) => Number.isInteger(n) && n >= 1)) {
      return "Укажите целое число месяцев для обоих окон, минимум по одному месяцу."
    }
    if ((s.valMonths + s.holdoutMonths) * 31 + 30 >= s.lookbackDays) {
      return "Увеличьте историю или сократите окна проверки, чтобы осталось время для обучения."
    }
    if (!Number.isInteger(s.perTicker) || s.perTicker < 1) return "Укажите число агентов на тикер, минимум 1."
    if (!Number.isInteger(s.nEnvs) || s.nEnvs < 1) return "Укажите число сред обучения, минимум 1."
    if (!Number.isFinite(s.timestepsScale) || s.timestepsScale < 0.05) {
      return "Укажите множитель шагов от 0,05."
    }
    if (![s.feePercent, s.borrowPercent, s.shortPercent].every((n) => Number.isFinite(n) && n >= 0 && n <= 100)) {
      return "Укажите ставки издержек от 0 до 100%."
    }
    if (!Number.isFinite(s.slippagePercent) || s.slippagePercent < 0 || s.slippagePercent >= 200 / 3) {
      return "Укажите проскальзывание от 0 до 66,66%."
    }
    return ""
  })

  async function loadDefaults() {
    settingsError.value = ""
    try {
      const d = await api.rlDefault()
      const tickers = d.tickers?.length ? d.tickers : d.ticker ? [d.ticker] : defaultSettings.tickers
      settings.value = {
        tickers: tickers.map((t) => t.toUpperCase()),
        perTicker: d.per_ticker_models ?? (tickers.length === 1 ? d.n_models : undefined) ?? defaultSettings.perTicker,
        lookbackDays: d.lookback_days ?? defaultSettings.lookbackDays,
        intervalMinutes: snapTrainInterval(d.interval_minutes ?? defaultSettings.intervalMinutes),
        holdoutMonths: d.holdout_months ?? defaultSettings.holdoutMonths,
        valMonths: d.val_months ?? defaultSettings.valMonths,
        timestepsScale: d.timesteps_scale ?? defaultSettings.timestepsScale,
        nEnvs: d.n_envs ?? defaultSettings.nEnvs,
        useAlpha: d.use_alpha ?? defaultSettings.useAlpha,
        feePercent: d.execution?.fee_rate == null ? defaultSettings.feePercent : d.execution.fee_rate * 100,
        slippagePercent: d.execution?.slippage == null ? defaultSettings.slippagePercent : d.execution.slippage * 100,
        borrowPercent: d.execution?.overnight_borrow_rate == null ? defaultSettings.borrowPercent : d.execution.overnight_borrow_rate * 100,
        shortPercent: d.execution?.overnight_short_rate == null ? defaultSettings.shortPercent : d.execution.overnight_short_rate * 100,
      }
    } catch (e) {
      settingsError.value = e instanceof Error ? e.message : String(e)
    }
  }

  async function loadSleeve(row: RlRow | null) {
    const request = ++sleeveRequest
    sleeveEquity.value = emptyEquity()
    sleeveError.value = ""
    const id = simId(row?.sim_dir)
    sleeveLoading.value = Boolean(id)
    if (!id) return
    try {
      const result = await api.simEquity(id)
      if (request === sleeveRequest) sleeveEquity.value = result
    } catch (e) {
      if (request === sleeveRequest) sleeveError.value = e instanceof Error ? e.message : String(e)
    } finally {
      if (request === sleeveRequest) sleeveLoading.value = false
    }
  }

  async function loadBoard() {
    const request = ++boardRequest
    boardError.value = ""
    boardLoading.value = true
    try {
      const result = await api.rlLeaderboard()
      if (request !== boardRequest) return
      leaderboard.value = result
      if (!board.value.some((row) => row.run_id === selected.value)) {
        selected.value = best.value?.run_id ?? board.value[0]?.run_id ?? ""
      }
      portfolioEquity.value = emptyEquity()
      portfolioError.value = ""
      if (result.portfolio?.ok && result.portfolio?.out_dir) {
        try {
          const equity = await api.rlPortfolioEquity()
          if (request === boardRequest) portfolioEquity.value = equity
        } catch (e) {
          if (request === boardRequest) portfolioError.value = e instanceof Error ? e.message : String(e)
        }
      }
    } catch (e) {
      if (request === boardRequest) boardError.value = e instanceof Error ? e.message : String(e)
    } finally {
      if (request === boardRequest) boardLoading.value = false
    }
  }

  function restoreDraft() {
    try {
      const raw = sessionStorage.getItem(DRAFT_KEY)
      if (!raw) return
      const draft = JSON.parse(raw) as Partial<typeof defaultSettings> & { selected?: string }
      const { selected: id, ...s } = draft
      // Old drafts omitted the ticker list when it was empty. Keep the explicit empty state.
      settings.value = { ...settings.value, ...s }
      selected.value = id ?? ""
    } catch {
      /* Storage can be unavailable in private sessions. */
    }
  }

  function init() {
    initialLoad ??= (async () => {
      restoring = true
      await loadDefaults()
      restoreDraft()
      restoring = false
      await loadBoard()
    })()
    return initialLoad
  }

  async function startSweep() {
    if (busy.value || validationError.value) return
    starting.value = true
    settingsError.value = ""
    try {
      const s = settings.value
      await jobs.start("train_rl_sweep", {
        tickers: [...s.tickers],
        per_ticker_models: s.perTicker,
        lookback_days: s.lookbackDays,
        interval_minutes: s.intervalMinutes,
        holdout_months: s.holdoutMonths,
        val_months: s.valMonths,
        timesteps_scale: s.timestepsScale,
        n_envs: s.nEnvs,
        use_alpha: s.useAlpha,
        execution: {
          fee_rate: s.feePercent / 100,
          slippage: s.slippagePercent / 100,
          overnight_borrow_rate: s.borrowPercent / 100,
          overnight_short_rate: s.shortPercent / 100,
        },
      })
    } catch (e) {
      settingsError.value = e instanceof Error ? e.message : String(e)
    } finally {
      starting.value = false
    }
  }

  function select(id: string) {
    selected.value = id
  }

  watch(selectedRow, (row) => void loadSleeve(row))
  watch([settings, selected], () => {
    if (restoring) return
    try {
      sessionStorage.setItem(DRAFT_KEY, JSON.stringify({ ...settings.value, selected: selected.value }))
    } catch {
      /* Storage can be unavailable in private sessions. */
    }
  }, { deep: true })
  watch(() => jobs.running, (current, previous) => {
    if (previous && current?.id !== previous.id && RL_JOB_TYPES.has(previous.type)) void loadBoard()
  })

  return {
    settings,
    leaderboard,
    board,
    best,
    portfolio,
    portfolioEquity,
    sleeveEquity,
    selected,
    selectedRow,
    busy,
    boardLoading,
    sleeveLoading,
    boardError,
    sleeveError,
    portfolioError,
    settingsError,
    validationError,
    init,
    loadBoard,
    loadDefaults,
    select,
    startSweep,
  }
})
