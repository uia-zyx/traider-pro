<script setup lang="ts">
import { computed, onMounted, ref, shallowRef, watch } from "vue"
import { ChevronLeft, ChevronRight, Play, Sparkles, RotateCcw, LineChart, RefreshCw } from "lucide-vue-next"
import { RouterLink } from "vue-router"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import YearTarget from "@/components/training/YearTarget.vue"
import type { TrailingYear } from "@/lib/labQuality"
import JobStrip from "@/components/desk/JobStrip.vue"
import DataTable from "@/components/desk/DataTable.vue"
import Select from "@/components/ui/Select.vue"
import TrainProgressChart from "@/components/charts/TrainProgressChart.vue"
import ReadinessGauge from "@/components/charts/ReadinessGauge.vue"
import BarStripChart from "@/components/charts/BarStripChart.vue"
import TickerPicker from "@/components/TickerPicker.vue"
import { api, type ModelInfo } from "@/lib/api"
import { num, pct, tone } from "@/lib/format"
import { formatIc, formatSharpe } from "@/lib/labQuality"
import { summarizeJobLogs } from "@/lib/jobLog"
import { ensureTickersCached } from "@/lib/marketData"
import {
  WIZARD_STEPS,
  canLeaveStep,
  clampStep,
  type WizardStep,
} from "@/lib/trainWizard"
import { useJobsStore } from "@/stores/jobs"
import { useLabStore } from "@/stores/lab"

const jobs = useJobsStore()
const lab = useLabStore()

const step = ref<WizardStep>(1)
const chartTab = ref<"quality" | "train" | "equity">("quality")

/** Алгоритмы Lab: лучший RL note (5) | α LightGBM */
type LabAlgo = "alpha" | "note_torch"
const NOTE_TORCH_5 = ["MTLR", "AFKS", "MAGN", "RUAL", "AFLT"] as const
const labAlgo = ref<LabAlgo>("alpha")
const algoOptions = [
  { value: "note_torch", label: "NoteTorch · имитация и RL" },
  { value: "alpha", label: "LightGBM · ранжирование" },
]

const screenBusy = ref(false)
const screenError = ref("")
const screenMessage = ref("")
const preparing = ref(false)
const trainError = ref("")
const screenInterval = ref<"1h" | "1d">("1h")
const screenTopN = ref(15)
const screenMinVal = ref(5_000_000)
type ScreenRow = {
  ticker: string
  name?: string
  score?: number | null
  style?: string
  chg_pct?: number | null
  valtoday?: number | null
  rv?: number | null
  bar_source?: string | null
  day_range?: number | null
}
const screenRows = ref<ScreenRow[]>([])

const styleLabel: Record<string, string> = {
  speculative: "Спекуляция",
  growth: "Рост",
  cyclical: "Цикличность",
  conservative: "Консерватив",
  default: "Обычная",
}

function describeRow(r: ScreenRow): string {
  const bits: string[] = []
  bits.push(styleLabel[String(r.style || "speculative")] || "Спекуляция")
  const chg = r.chg_pct != null ? Math.abs(Number(r.chg_pct)) : 0
  const rv = r.rv != null ? Number(r.rv) : 0
  if (chg >= 2 || rv >= 0.25) bits.push("высокая подвижность")
  else if (chg >= 0.8 || rv >= 0.12) bits.push("умеренное движение")
  else bits.push("спокойнее рынка")
  if (r.valtoday != null && Number(r.valtoday) >= 5e8) bits.push("ликвидная")
  else if (r.valtoday != null && Number(r.valtoday) < 5e7) bits.push("тонкий стакан")
  return bits.join(" · ")
}

const screenCols = [
  { key: "pick", label: "" },
  { key: "ticker", label: "Тикер" },
  { key: "name", label: "Название" },
  { key: "desc", label: "Описание" },
  { key: "score", label: "Score" },
  { key: "chg", label: "Δ%" },
  { key: "val", label: "Оборот" },
  { key: "rv", label: "RV" },
]

const screenTable = computed(() =>
  screenRows.value.map((r) => ({
    ...r,
    pick: lab.tickers.includes(r.ticker) ? "✓" : "",
    name: r.name || r.ticker,
    desc: describeRow(r),
    score: r.score != null ? Number(r.score).toFixed(3) : "—",
    chg: r.chg_pct != null ? `${Number(r.chg_pct).toFixed(2)}%` : "—",
    val:
      r.valtoday != null
        ? `${(Number(r.valtoday) / 1e6).toFixed(1)} млн`
        : "—",
    rv: r.rv != null ? Number(r.rv).toFixed(3) : "—",
  })),
)

const intervalOptions = [
  { value: "1h", label: "1 час (быстрее)" },
  { value: "1d", label: "1 день" },
]

function isoDay(d: Date) {
  return d.toISOString().slice(0, 10)
}
const _today = new Date()
const _from = new Date(_today)
_from.setMonth(_from.getMonth() - 6)
const simFrom = ref(isoDay(_from))
const simTo = ref(isoDay(_today))
const simBusy = ref(false)
const simLeverage = ref(1)
const simAutoLeverage = ref(false)
const simError = ref("")
const simMetrics = shallowRef<Record<string, unknown> | null>(null)
const simRunId = ref("")
const models = shallowRef<ModelInfo[]>([])
const modelId = ref("")
const modelOptions = computed(() =>
  models.value.map((m) => ({ value: m.id, label: m.name || m.id })),
)

const busy = computed(() => lab.busy || screenBusy.value || simBusy.value || preparing.value)
const ready = computed(() => lab.readiness)
const sum = computed(() => lab.summary)
const sharpeGoal = computed(() => `Цель Sharpe ${sum.value?.target_sharpe_min ?? 5}–${sum.value?.target_sharpe_max ?? 10}`)
const sharpeStatus = computed(() => {
  const summary = sum.value
  if (summary?.target_status === "below") return "Ниже цели"
  if (summary?.target_status === "reached") {
    return (summary.oos_sharpe ?? 0) > (summary.target_sharpe_max ?? 10) ? "Выше диапазона" : "В целевом диапазоне"
  }
  return "Недостаточно данных"
})
const validAlphaWindow = computed(() => Number.isInteger(lab.lookbackDays) && lab.lookbackDays >= 60
  && Number.isInteger(lab.holdoutMonths) && lab.holdoutMonths >= 1
  && Number.isInteger(lab.horizon) && lab.horizon >= 6
  && lab.lookbackDays > lab.holdoutMonths * 31 + 30)
const canTrain = computed(() => lab.tickers.length >= 2 && (
  labAlgo.value === "note_torch"
    ? Number.isInteger(lab.holdoutMonths) && lab.holdoutMonths >= 1
    : validAlphaWindow.value
))

type NoteResult = {
  holdout?: { trailing_year?: TrailingYear | null; ret?: number; sharpe?: number; n_days?: number; max_dd?: number; n_trades?: number }
  best_val?: { ret?: number; sharpe?: number; conf_thresh?: number; sticky_every?: number }
  evaluation_protocol?: { sharpe_target?: [number, number]; policy_holdout_evaluations?: number }
}
const noteResult = shallowRef<NoteResult | null>(null)
const noteTarget = computed(() => {
  const target = noteResult.value?.evaluation_protocol?.sharpe_target
  const score = noteResult.value?.holdout?.sharpe
  if (!target || score == null || !Number.isFinite(score)) return null
  const [min, max] = target
  return `Цель Sharpe ${min}–${max} · ${score < min ? "Ниже цели" : score > max ? "Выше диапазона" : "В целевом диапазоне"}`
})
const noteResultError = ref("")
const noteLoading = ref(false)
const recentNote = computed(() => jobs.jobs.find((job) => job.type === "train_note_torch" && job.status === "completed")?.id)
watch([labAlgo, recentNote], async ([algo, id], _, onCleanup) => {
  let stale = false
  onCleanup(() => { stale = true })
  noteResult.value = null
  noteResultError.value = ""
  noteLoading.value = algo === "note_torch" && Boolean(id)
  if (algo !== "note_torch" || !id) return
  try {
    const result = await api.jobResult(id)
    if (!stale) noteResult.value = result as NoteResult
  } catch (e) {
    if (!stale) noteResultError.value = e instanceof Error ? e.message : String(e)
  } finally {
    if (!stale) noteLoading.value = false
  }
}, { immediate: true })

const trainSummary = computed(() => summarizeJobLogs(jobs.logLines))
const trainPoints = computed(() => trainSummary.value.points)

const stepOk = computed(() =>
  step.value === 2 ? canTrain.value : canLeaveStep(step.value, {
    tickers: lab.tickers,
    lookbackDays: lab.lookbackDays,
    intervalMinutes: 10,
  }),
)

watch(
  () => jobs.running?.id,
  (id) => {
    if (id) chartTab.value = "train"
  },
)
watch(
  () => lab.quality?.charts.fold_sharpes.length,
  (n) => {
    if (n && n > 0 && !jobs.running) chartTab.value = "quality"
  },
)

function applyAutoOptimum() {
  lab.applyAutoOptimum()
}

function next() {
  if (!stepOk.value) return
  step.value = clampStep(step.value + 1)
}

function back() {
  step.value = clampStep(step.value - 1)
}

async function ensureTrainData() {
  if (!lab.tickers.length) return
  const result = await ensureTickersCached(lab.tickers, {
    lookback_days: lab.lookbackDays,
    interval: 10,
    source: "moex",
  })
  if (result.failed.length) {
    const detail = result.failed.map(({ ticker, error }) => `${ticker} · ${error}`).join(", ")
    throw new Error(`Свечи недоступны для ${detail}`)
  }
}

function toggleScreenTicker(t: string) {
  const u = t.toUpperCase()
  if (lab.tickers.includes(u)) lab.tickers = lab.tickers.filter((x) => x !== u)
  else lab.tickers = [...lab.tickers, u]
}

async function runMoexScreen() {
  screenBusy.value = true
  screenError.value = ""
  screenMessage.value = ""
  try {
    const res = await api.pipelineScreen({
      top_n: screenTopN.value,
      interval: screenInterval.value,
      min_valtoday: screenMinVal.value,
      min_bars: screenInterval.value === "1d" ? 60 : 80,
      force_board: false,
      apply: false,
    })
    screenRows.value = (res.screen || []) as ScreenRow[]
    const picked = (res.tickers || []).map(String)
    screenMessage.value = picked.length ? `Предложено бумаг: ${picked.length}` : "Подходящих бумаг не найдено."
  } catch (e) {
    screenError.value = e instanceof Error ? e.message : String(e)
  } finally {
    screenBusy.value = false
  }
}

async function applyScreenToPrefs() {
  if (lab.tickers.length < 2) {
    screenError.value = "Выберите ≥2 бумаги"
    return
  }
  screenBusy.value = true
  screenError.value = ""
  screenMessage.value = ""
  try {
    await api.pipelineApply({
      tickers: [...lab.tickers],
      also_watch: false,
      default_signal: labAlgo.value === "note_torch" ? "note_torch" : "alpha",
    })
    screenMessage.value = "Настройки торговли обновлены."
    try {
      sessionStorage.setItem("traider.lab.algo", labAlgo.value)
    } catch {
      /* ignore */
    }
  } catch (e) {
    screenError.value = e instanceof Error ? e.message : String(e)
  } finally {
    screenBusy.value = false
  }
}

async function runTraining(walkForwardOnly = false) {
  if (busy.value || !canTrain.value) return
  preparing.value = true
  trainError.value = ""
  chartTab.value = "train"
  try {
    if (labAlgo.value === "note_torch") {
      await jobs.start("train_note_torch", {
        tickers: [...lab.tickers],
        holdout_months: lab.holdoutMonths,
        experiment_dir: "experiments/study_note_torch_5",
      })
    } else {
      await ensureTrainData()
      if (walkForwardOnly) await lab.startWalkForward()
      else await lab.startPipeline()
    }
  } catch (e) {
    trainError.value = e instanceof Error ? e.message : String(e)
  } finally {
    preparing.value = false
  }
}

async function loadScreen() {
  try {
    const result = await api.pipelineStatus()
    if (!screenRows.value.length) screenRows.value = (result.speculate?.screen ?? []) as ScreenRow[]
  } catch (e) {
    if (!screenBusy.value) screenError.value = e instanceof Error ? e.message : String(e)
  }
}

async function loadModels() {
  try {
    models.value = await api.listModels("alpha")
    if (!models.value.some((m) => m.id === modelId.value)) modelId.value = models.value[0]?.id ?? ""
  } catch {
    models.value = []
  }
}

async function runSimulation() {
  if (lab.tickers.length < 2) {
    simError.value = "Нужно ≥2 тикера из скрининга"
    return
  }
  if (!simFrom.value || !simTo.value || simFrom.value > simTo.value) {
    simError.value = "Проверьте даты симуляции"
    return
  }
  if (labAlgo.value === "note_torch") {
    simError.value = "Для умной модели результат уже в журнале обучения. Классическую можно прогнать здесь."
    return
  }
  if (!simAutoLeverage.value && (!Number.isFinite(simLeverage.value) || simLeverage.value < 1 || simLeverage.value > 50)) {
    simError.value = "Укажите плечо от 1× до 50×."
    return
  }
  if (!modelId.value) {
    simError.value = "Выберите сохранённую модель"
    return
  }
  simBusy.value = true
  simError.value = ""
  simMetrics.value = null
  simRunId.value = ""
  try {
    const m = models.value.find((x) => x.id === modelId.value)
    const res = await api.autoLiveSimulate({
      date_from: simFrom.value,
      date_to: simTo.value,
      model: m?.path || m?.id || modelId.value || undefined,
      tickers: [...lab.tickers],
      signal: "alpha",
      lookback_days: lab.lookbackDays,
      auto_leverage: simAutoLeverage.value,
      leverage: simAutoLeverage.value ? undefined : simLeverage.value,
    })
    simRunId.value = res.run_id || ""
    simMetrics.value = (res.metrics as Record<string, unknown>) || null
  } catch (e) {
    simError.value = e instanceof Error ? e.message : String(e)
  } finally {
    simBusy.value = false
  }
}

function simNum(key: string): string {
  const v = simMetrics.value?.[key]
  const n = typeof v === "number" ? v : NaN
  if (!Number.isFinite(n)) return "—"
  if (key === "ret" || key === "max_dd") return `${(n * 100).toFixed(1)}%`
  if (key === "sharpe") return n.toFixed(2)
  return String(Math.round(n))
}

onMounted(async () => {
  await Promise.all([lab.init(), loadModels(), loadScreen()])
  if (jobs.running) chartTab.value = "train"
  try {
    const s = sessionStorage.getItem("traider.lab.step")
    if (s) step.value = clampStep(Number(s))
    const a = sessionStorage.getItem("traider.lab.algo")
    if (a === "alpha" || a === "note_torch") labAlgo.value = a
  } catch {
    /* ignore */
  }
})

watch(labAlgo, (a) => {
  try {
    sessionStorage.setItem("traider.lab.algo", a)
  } catch {
    /* ignore */
  }
})

watch(step, (s) => {
  if (s === 4) void loadModels()
  try {
    sessionStorage.setItem("traider.lab.step", String(s))
  } catch {
    /* ignore */
  }
})
</script>

<template>
  <div class="flex w-full flex-col gap-3 pb-8 pt-1" data-testid="lab-wizard">
    <div class="flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 class="text-xl font-semibold tracking-tight">Лаборатория</h1>
        <p class="text-sm text-muted-foreground">
          <template v-if="labAlgo === 'note_torch'">
            Отбор бумаг → обучение в два шага → проверка и торговля
          </template>
          <template v-else>
            Отбор бумаг → обучение → проверка качества → торговля
          </template>
        </p>
      </div>
      <label class="flex min-w-[12rem] flex-col text-[10px] uppercase text-muted-foreground">
        Алгоритм
        <Select
          v-model="labAlgo"
          :options="algoOptions"
          class="mt-1 normal-case"
          data-testid="lab-algo"
        />
      </label>
      <RouterLink to="/rl" class="self-center text-sm font-medium text-primary hover:underline">Обучение RL</RouterLink>
      <div v-if="labAlgo === 'alpha'" class="grid w-full grid-cols-2 gap-3 sm:flex-1 sm:grid-cols-3" data-testid="lab-metrics">
        <Stat
          label="Sharpe вне обучения"
          :value="formatSharpe(sum?.oos_sharpe)"
          :tone="tone(sum?.oos_sharpe)"
          :hint="`${sharpeGoal} · ${sharpeStatus}`"
        />
        <Stat
          label="Rank IC"
          :value="formatIc(sum?.mean_test_rank_ic ?? sum?.cv_rank_ic_mean)"
          :tone="tone(sum?.mean_test_rank_ic ?? sum?.cv_rank_ic_mean)"
          :hint="sum?.holdout_rank_ic != null ? `holdout ${formatIc(sum.holdout_rank_ic)}` : 'кросс-секция'"
        />
        <Stat
          label="Готовность"
          :value="ready ? String(ready.score) : '—'"
          :tone="ready && ready.score >= 55 ? 'buy' : ready ? 'sell' : 'muted'"
          :hint="ready?.label || 'обучите модель'"
        />
      </div>
    </div>

    <YearTarget v-if="labAlgo === 'alpha'" :metrics="sum?.trailing_year" />
    <div class="grid grid-cols-2 gap-1 rounded-md border border-border p-1 sm:grid-cols-4 lg:max-w-3xl" data-testid="wizard-steps">
      <button
        v-for="s in WIZARD_STEPS"
        :key="s.id"
        type="button"
        class="rounded px-2 py-1.5 text-center transition-colors"
        :data-testid="`wizard-step-${s.id}`"
        :class="step === s.id ? 'bg-primary/15 text-primary' : 'text-muted-foreground'"
        :aria-current="step === s.id ? 'step' : undefined"
        @click="step = s.id"
      >
        <span class="block text-[11px] uppercase tracking-wide">{{ s.id }}. {{ s.title }}</span>
        <span class="mt-0.5 block text-[10px] opacity-70">{{ s.hint }}</span>
      </button>
    </div>

    <div class="grid gap-3 xl:grid-cols-[minmax(0,1.05fr)_minmax(0,0.95fr)]">
      <div class="flex min-w-0 flex-col gap-3">
        <Panel v-if="step === 1" title="1 · Скрининг MOEX" data-testid="wizard-panel-1">
          <p class="mb-3 text-[11px] text-muted-foreground">
            Фильтр лучших бумаг с TQBR (ISS API: оборот, Δ%, диапазон дня) → оценка на
            {{ screenInterval === "1d" ? "дневках" : "часах" }} (high/low/close/volume). Без шага торговли —
            только отбор и дальше обучение.
          </p>
          <div class="mb-3 grid gap-2 sm:grid-cols-3">
            <label class="text-[10px] uppercase text-muted-foreground">
              Интервал оценки
              <Select v-model="screenInterval" :options="intervalOptions" class="mt-1" />
            </label>
            <label class="text-[10px] uppercase text-muted-foreground">
              Топ-N
              <Input v-model.number="screenTopN" type="number" min="3" max="40" class="mt-1" />
            </label>
            <label class="text-[10px] uppercase text-muted-foreground">
              Мин. оборот ₽
              <Input v-model.number="screenMinVal" type="number" min="0" class="mt-1" />
            </label>
          </div>
          <div class="mb-3 flex flex-wrap gap-2">
            <Button
              type="button"
              size="sm"
              :disabled="screenBusy"
              data-testid="lab-moex-screen"
              @click="runMoexScreen"
            >
              <RefreshCw class="h-3.5 w-3.5" />
              Подобрать с MOEX
            </Button>
            <Button
              type="button"
              size="sm"
              variant="secondary"
              :disabled="screenBusy || lab.tickers.length < 2"
              data-testid="lab-apply-pipeline"
              @click="applyScreenToPrefs"
            >
              В торговлю · {{ labAlgo === "note_torch" ? "Умная" : "Классическая" }}
            </Button>
            <span class="self-center text-[11px] text-muted-foreground">
              выбрано {{ lab.tickers.length }} · алгоритм сверху
            </span>
          </div>
          <p v-if="screenError" class="mb-2 text-xs text-destructive" role="alert">{{ screenError }}</p>
          <p v-if="screenMessage" class="mb-2 text-xs text-muted-foreground" role="status">{{ screenMessage }}</p>
          <Button
            v-if="screenRows.length" type="button" size="sm" variant="outline" class="mb-2"
            @click="lab.tickers = screenRows.map((row) => row.ticker)"
          >Выбрать результаты скрининга</Button>
          <DataTable
            v-if="screenTable.length"
            class="mb-3 max-h-64"
            :columns="screenCols"
            :rows="screenTable"
            dense
            data-testid="lab-screen-table"
            @row-click="(r) => toggleScreenTicker(String((r as Record<string, unknown>).ticker || ''))"
          />
          <TickerPicker
            v-model="lab.tickers"
            :auto-defaults="false"
            :lookback-days="lab.lookbackDays"
            :interval="10"
            label="Или вручную"
            hint="Выберите или добавьте от двух бумаг. Модель использует весь выбранный список."
          />
        </Panel>

        <Panel v-else-if="step === 2" title="2 · Окно оценки" data-testid="wizard-panel-2">
          <div v-if="labAlgo === 'note_torch'" class="space-y-2">
            <label class="block max-w-[14rem] text-xs text-muted-foreground">
              Итоговый тест, месяцев
              <Input v-model.number="lab.holdoutMonths" type="number" min="1" class="mt-1" />
            </label>
            <p class="text-xs text-muted-foreground">Для проверки годовой цели выберите 12 месяцев и загрузите историю с запасом на обучение.</p>
          </div>
          <div v-else class="space-y-3">
            <div class="grid grid-cols-2 gap-3 md:grid-cols-3">
              <label class="text-[10px] uppercase text-muted-foreground">
                История дн.
                <Input
                  v-model.number="lab.lookbackDays"
                  type="number"
                  min="60"
                  class="mt-1"
                  data-testid="lookback-days"
                />
              </label>
              <label class="text-[10px] uppercase text-muted-foreground">
                Тест мес.
                <Input
                  v-model.number="lab.holdoutMonths"
                  type="number"
                  min="1"
                  class="mt-1"
                  data-testid="holdout-months"
                />
              </label>
              <label class="text-[10px] uppercase text-muted-foreground">
                Горизонт бар
                <Input
                  v-model.number="lab.horizon"
                  type="number"
                  min="6"
                  class="mt-1"
                  data-testid="horizon-bars"
                />
              </label>
            </div>
            <p class="rounded-md border border-amber-500/30 bg-amber-500/5 px-3 py-2 text-[11px] text-amber-800 dark:text-amber-200">
              Walk-forward оценивает модель по периодам за пределами обучения. Для следующей независимой проверки используйте ещё не просмотренный период.
            </p>
            <Button type="button" variant="secondary" size="sm" data-testid="time-auto" @click="applyAutoOptimum">
              <Sparkles class="h-3.5 w-3.5" /> Авто-окно (1500д / h54)
            </Button>
          </div>
        </Panel>

        <Panel
          v-else-if="step === 3"
          title="3 · Обучение"
          data-testid="wizard-panel-3"
        >
          <template v-if="labAlgo === 'note_torch'">
            <p class="mb-3 text-[11px] text-muted-foreground">
              Сначала NoteTorch обучается имитации базовой стратегии, затем уточняет политику методом RL.
            </p>
            <div class="mt-3 flex flex-wrap items-center gap-2">
              <Button
                size="sm"
                :disabled="busy || !canTrain"
                data-testid="start-train"
                @click="runTraining()"
              >
                <Play class="h-3.5 w-3.5" />
                {{ preparing ? "Подготовка…" : `Обучить · ${lab.tickers.length} бумаг` }}
              </Button>
              <Button
                type="button"
                size="sm"
                variant="outline"
                @click="lab.tickers = [...NOTE_TORCH_5]"
              >
                Набор по умолчанию
              </Button>
            </div>
          </template>
          <template v-else>
            <div class="mb-3 flex flex-wrap gap-1.5">
              <Button type="button" variant="secondary" size="sm" data-testid="train-auto" @click="applyAutoOptimum">
                <Sparkles class="h-3.5 w-3.5" /> Авто-настройки
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                :disabled="busy"
                data-testid="train-reset"
                @click="lab.applyAutoOptimum()"
              >
                <RotateCcw class="h-3.5 w-3.5" /> Сброс
              </Button>
            </div>

            <div class="grid gap-2 text-xs text-muted-foreground">
              <label class="flex items-center gap-2">
                <input v-model="lab.volScale" type="checkbox" class="rounded border-border" data-testid="vol-scale" />
                Учитывать волатильность в метках walk-forward
              </label>
              <p>Обучение → проверка на истории → симуляция.</p>
            </div>

            <div class="mt-3 flex flex-wrap items-center gap-2">
              <Button
                size="sm"
                :disabled="busy || !canTrain"
                data-testid="start-train"
                @click="runTraining()"
              >
                <Play class="h-3.5 w-3.5" />
                {{ preparing ? "Подготовка…" : `Обучить · ${lab.tickers.length} бумаг` }}
              </Button>
              <Button
                type="button"
                variant="outline"
                size="sm"
                :disabled="busy || !canTrain"
                data-testid="start-wf"
                @click="runTraining(true)"
              >
                <LineChart class="h-3.5 w-3.5" />
                Только WF
              </Button>
              <span class="text-[11px] text-muted-foreground">{{ lab.tickers.length }} бумаг · h{{ lab.horizon }}</span>
            </div>
            <p v-if="!validAlphaWindow" class="mt-2 text-xs text-muted-foreground">Проверьте длину истории, тестовое окно и горизонт на шаге «Окно».</p>
            <p v-if="sum?.blend_sharpe != null" class="mt-2 text-[11px] text-muted-foreground">
              Blend с трендом (equal risk): Sharpe
              <span class="font-medium text-foreground">{{ formatSharpe(sum.blend_sharpe) }}</span>
              <span v-if="sum.blend_criterion"> · гейт ≥1 ✓</span>
            </p>
          </template>
          <p v-if="trainError" class="mt-2 text-xs text-destructive" role="alert">{{ trainError }}</p>
        </Panel>

        <Panel v-else title="4 · Симуляция по датам" data-testid="wizard-panel-4">
          <p class="mb-3 text-[11px] text-muted-foreground">
            Выбранные даты могут пересекаться с обучением модели. Независимую оценку смотрите в отчёте walk-forward.
          </p>
          <div class="grid gap-3 sm:grid-cols-2">
            <label class="text-[10px] uppercase text-muted-foreground sm:col-span-2">
              Модель
              <Select v-model="labAlgo" :options="algoOptions" class="mt-1" data-testid="lab-sim-algo" />
            </label>
            <label
              v-if="labAlgo === 'alpha'"
              class="text-[10px] uppercase text-muted-foreground sm:col-span-2"
            >
              Сохранённая модель
              <Select v-model="modelId" :options="modelOptions" class="mt-1" placeholder="Модель" />
            </label>
            <p
              v-else
              class="rounded-md border border-border bg-muted/20 px-3 py-2 text-[11px] text-muted-foreground sm:col-span-2"
            >
              Последний доступный отчёт NoteTorch показан рядом с журналом обучения.
            </p>
            <label v-if="labAlgo === 'alpha'" class="text-[10px] uppercase text-muted-foreground">
              С
              <Input v-model="simFrom" type="date" class="mt-1" data-testid="lab-sim-from" />
            </label>
            <label v-if="labAlgo === 'alpha'" class="text-[10px] uppercase text-muted-foreground">
              По
              <Input v-model="simTo" type="date" class="mt-1" data-testid="lab-sim-to" />
            </label>
          </div>
          <div v-if="labAlgo === 'alpha'" class="mt-3 flex flex-wrap items-end gap-3">
            <label class="space-y-1 text-xs text-muted-foreground">
              <span>Плечо</span>
              <Input v-model.number="simLeverage" type="number" min="1" max="50" step="0.1" :disabled="simAutoLeverage || simBusy" />
            </label>
            <label class="flex items-center gap-2 py-1 text-sm">
              <input v-model="simAutoLeverage" type="checkbox" :disabled="simBusy" />
              Подбирать плечо автоматически
            </label>
          </div>
          <div v-if="labAlgo === 'alpha'" class="mt-3 flex flex-wrap items-center gap-2">
            <Button
              size="sm"
              :disabled="simBusy || lab.tickers.length < 2 || !modelId"
              data-testid="lab-sim-run"
              @click="runSimulation"
            >
              <Play class="h-3.5 w-3.5" />
              {{ simBusy ? "Считаем…" : "Запустить симуляцию" }}
            </Button>
            <span v-if="simRunId" class="text-[11px] text-muted-foreground">{{ simRunId }}</span>
          </div>
          <p v-if="simError" class="mt-2 text-xs text-destructive">{{ simError }}</p>
          <div v-if="simMetrics" class="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
            <Stat label="Доходность" :value="simNum('ret')" />
            <Stat label="Sharpe" :value="simNum('sharpe')" />
            <Stat label="Max DD" :value="simNum('max_dd')" />
            <Stat label="Сделок" :value="simNum('n_trades')" />
          </div>

          <RouterLink
            v-if="simRunId"
            :to="{ path: '/sim', query: { id: simRunId } }"
            class="mt-3 inline-block text-sm text-primary hover:underline"
          >Открыть отчёт симуляции</RouterLink>
        </Panel>

        <div class="flex max-w-xs gap-1.5">
          <Button
            type="button"
            variant="outline"
            size="sm"
            :disabled="step === 1"
            data-testid="wizard-back"
            @click="back"
          >
            <ChevronLeft class="h-3.5 w-3.5" /> Назад
          </Button>
          <Button
            type="button"
            size="sm"
            :disabled="step === 4 || !stepOk"
            data-testid="wizard-next"
            @click="next"
          >
            Далее <ChevronRight class="h-3.5 w-3.5" />
          </Button>
        </div>

        <JobStrip />
      </div>

      <div class="flex min-w-0 flex-col gap-3">
        <Panel :title="labAlgo === 'alpha' ? 'Качество LightGBM' : 'Ход обучения NoteTorch'" body-class="!pt-2">
          <div v-if="labAlgo === 'alpha'" class="mb-2 flex flex-wrap gap-1 border-b border-border pb-2">
            <button
              type="button"
              class="rounded px-2.5 py-1 text-xs transition-colors"
              :class="chartTab === 'quality' ? 'bg-primary/15 text-primary' : 'text-muted-foreground hover:bg-muted/40'"
              data-testid="chart-tab-quality"
              @click="chartTab = 'quality'"
            >
              Готовность
            </button>
            <button
              type="button"
              class="rounded px-2.5 py-1 text-xs transition-colors"
              :class="chartTab === 'train' ? 'bg-primary/15 text-primary' : 'text-muted-foreground hover:bg-muted/40'"
              data-testid="chart-tab-train"
              @click="chartTab = 'train'"
            >
              Ход обучения
            </button>
            <button
              type="button"
              class="rounded px-2.5 py-1 text-xs transition-colors"
              :class="chartTab === 'equity' ? 'bg-primary/15 text-primary' : 'text-muted-foreground hover:bg-muted/40'"
              data-testid="chart-tab-equity"
              @click="chartTab = 'equity'"
            >
              Месяцы WF
            </button>
          </div>

          <div v-if="labAlgo === 'alpha' && chartTab === 'quality'" class="space-y-4">
            <div v-if="sum?.oos_days != null" class="text-xs text-muted-foreground">
              <p>Покрытие теста · {{ sum.oos_days }} дн. · {{ sum.oos_trades ?? '—' }} сделок · {{ sum.oos_folds ?? '—' }} фолдов</p>
              <p v-if="sum.target_min_days != null" class="mt-1">
                Минимум для оценки цели · {{ sum.target_min_days }} дн. · {{ sum.target_min_trades }} сделок · {{ sum.target_min_folds }} фолдов
              </p>
            </div>
            <ReadinessGauge
              v-if="ready"
              :score="ready.score"
              :label="ready.label"
              :detail="ready.detail"
            />
            <p v-else class="py-6 text-center text-sm text-muted-foreground">
              После nested WF здесь будет оценка 0–100: насколько модель реально обучена.
            </p>

            <div>
              <p class="mb-1 text-[10px] uppercase tracking-wide text-muted-foreground">
                Sharpe по тестовым месяцам walk-forward
              </p>
              <BarStripChart
                :values="lab.quality?.charts.fold_sharpes || []"
                :labels="lab.quality?.charts.fold_tags || []"
                diverging
                :height="150"
                :format="(v) => v.toFixed(2)"
              />
            </div>
            <div>
              <p class="mb-1 text-[10px] uppercase tracking-wide text-muted-foreground">
                Rank IC по фолдам (тест)
              </p>
              <BarStripChart
                :values="lab.quality?.charts.fold_ics || []"
                :labels="lab.quality?.charts.fold_tags || []"
                color="#0d9488"
                :height="120"
                :format="(v) => v.toFixed(3)"
              />
            </div>
          </div>

          <div v-else-if="labAlgo === 'note_torch' || chartTab === 'train'" class="space-y-3">
            <div>
              <p class="mb-1 text-[10px] uppercase tracking-wide text-muted-foreground">
                Живой лог · validation (если есть точки агентов) / прогресс job
              </p>
              <TrainProgressChart :points="trainPoints" metric="val" :height="170" />
            </div>
            <div
              v-if="labAlgo === 'alpha' && lab.quality?.charts.cv_rank_ics?.length"
              class="rounded-md border border-border bg-muted/20 px-3 py-2"
            >
              <p class="text-[10px] uppercase text-muted-foreground">CV rank IC по фолдам обучения</p>
              <p class="mt-1 font-mono text-sm tabular-nums">
                {{ lab.quality.charts.cv_rank_ics.map((x) => x.toFixed(3)).join(" · ") }}
              </p>
            </div>
            <pre
              v-if="jobs.logLines.length"
              class="max-h-40 overflow-auto rounded-md bg-muted/40 p-2 text-[10px] leading-relaxed text-muted-foreground"
            >{{ jobs.logLines.slice(-40).join("\n") }}</pre>
            <p v-else class="py-8 text-center text-sm text-muted-foreground">
              Здесь появится журнал выбранной задачи обучения
            </p>
          </div>

          <div v-else>
            <p class="mb-1 text-[10px] uppercase tracking-wide text-muted-foreground">
              Доходность тестовых месяцев · %
            </p>
            <BarStripChart
              v-if="lab.quality?.charts.fold_rets?.length"
              :values="lab.quality.charts.fold_rets.map((r) => r * 100)"
              :labels="lab.quality?.charts.fold_tags || []"
              diverging
              :height="220"
              :format="(v) => `${v.toFixed(1)}%`"
            />
            <p v-else class="py-12 text-center text-sm text-muted-foreground">
              Кривая месяцев появится после walk-forward
            </p>
          </div>
        </Panel>

        <Panel v-if="labAlgo === 'note_torch'" title="Отложенный тест NoteTorch">
          <template v-if="noteResult?.holdout">
            <div class="grid grid-cols-2 gap-2 sm:grid-cols-4">
              <Stat label="Sharpe" :value="num(noteResult.holdout.sharpe)" :tone="tone(noteResult.holdout.sharpe)" />
              <Stat label="Доходность" :value="pct(noteResult.holdout.ret)" :tone="tone(noteResult.holdout.ret)" />
              <Stat label="Макс. просадка" :value="pct(noteResult.holdout.max_dd)" />
              <Stat label="Сделок" :value="num(noteResult.holdout.n_trades, 0)" />
            </div>
            <p v-if="noteResult.evaluation_protocol" class="mt-3 text-xs text-muted-foreground">
              {{ num(noteResult.holdout.n_days, 0) }} торговых дней · Sharpe валидации {{ num(noteResult.best_val?.sharpe) }}
              · порог уверенности {{ num(noteResult.best_val?.conf_thresh) }} · проверка сигнала каждые {{ num(noteResult.best_val?.sticky_every, 0) }} баров
            </p>
            <YearTarget :metrics="noteResult.holdout.trailing_year" />
            <p v-else class="mt-3 text-xs text-muted-foreground">Для этого отчёта протокол оценки не записан.</p>
            <p v-if="noteTarget" class="mt-2 text-xs font-medium">{{ noteTarget }}</p>
          </template>
          <p v-else-if="noteResultError" class="text-xs text-destructive" role="alert">{{ noteResultError }}</p>
          <p v-else class="text-sm text-muted-foreground">{{ noteLoading ? "Загружаем отчёт…" : "Завершённых прогонов пока нет." }}</p>
        </Panel>

        <Panel v-if="labAlgo === 'alpha'" title="Тестовые месяцы WF" body-class="!p-0" data-testid="lab-board">
          <div class="max-h-[min(50vh,480px)] divide-y divide-border overflow-auto">
            <button
              v-for="row in lab.board"
              :key="row.id"
              type="button"
              class="flex min-h-10 w-full items-center justify-between gap-2 px-3 py-1.5 text-left text-sm active:bg-muted/40"
              :class="lab.selectedFold === row.id ? 'bg-primary/10 text-primary' : ''"
              :data-testid="`board-row-${row.id}`"
              @click="lab.selectedFold = row.id"
            >
              <span class="min-w-0">
                <span class="text-[13px] font-medium">#{{ row.fold }} · {{ row.period }}</span>
                <span class="mt-0.5 block text-[10px] text-muted-foreground">
                  IC {{ formatIc(row.test_rank_ic) }} · сделок {{ row.n_trades ?? "—" }}
                </span>
              </span>
              <span class="shrink-0 text-right text-xs">
                <span
                  class="desk-num block font-medium"
                  :class="(row.sharpe ?? 0) >= 0 ? 'buy' : 'sell'"
                >
                  Sh {{ formatSharpe(row.sharpe) }}
                </span>
                <span class="text-[10px] text-muted-foreground">{{ pct(row.ret) }}</span>
              </span>
            </button>
            <p v-if="!lab.board.length" class="py-8 text-center text-sm text-muted-foreground">
              Список месяцев появится после nested walk-forward
            </p>
          </div>
        </Panel>
        <Panel v-if="labAlgo === 'alpha' && lab.selectedRow" :title="`Фолд · ${lab.selectedRow.period}`">
          <div class="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <Stat label="Sharpe" :value="num(lab.selectedRow.sharpe)" :tone="tone(lab.selectedRow.sharpe)" />
            <Stat label="Доходность" :value="pct(lab.selectedRow.ret)" :tone="tone(lab.selectedRow.ret)" />
            <Stat label="Макс. просадка" :value="pct(lab.selectedRow.max_dd)" />
            <Stat label="Сделок" :value="num(lab.selectedRow.n_trades, 0)" />
          </div>
        </Panel>
        <p v-if="labAlgo === 'alpha' && lab.error" class="text-sm text-destructive">{{ lab.error }}</p>
      </div>
    </div>
  </div>
</template>
