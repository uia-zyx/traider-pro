<script setup lang="ts">
import { computed, onMounted, ref, shallowRef, watch } from "vue"
import { ChevronLeft, ChevronRight, Play, Sparkles, RotateCcw, LineChart, RefreshCw, Droplets } from "lucide-vue-next"
import { useRlStore } from "@/stores/rl"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import JobStrip from "@/components/desk/JobStrip.vue"
import DataTable from "@/components/desk/DataTable.vue"
import Select from "@/components/ui/Select.vue"
import TrainProgressChart from "@/components/charts/TrainProgressChart.vue"
import ReadinessGauge from "@/components/charts/ReadinessGauge.vue"
import BarStripChart from "@/components/charts/BarStripChart.vue"
import TickerPicker from "@/components/TickerPicker.vue"
import { api, type ModelInfo } from "@/lib/api"
import { pct, tone } from "@/lib/format"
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
const rl = useRlStore()

const step = ref<WizardStep>(1)
const chartTab = ref<"quality" | "train" | "equity">("quality")

/** Алгоритмы Lab: лучший RL note (5) | α LightGBM */
type LabAlgo = "alpha" | "note_torch"
const NOTE_TORCH_5 = ["MTLR", "AFKS", "MAGN", "RUAL", "AFLT"] as const
const labAlgo = ref<LabAlgo>("note_torch")
const algoOptions = [
  { value: "note_torch", label: "Умная модель" },
  { value: "alpha", label: "Классическая" },
]

const screenBusy = ref(false)
const screenError = ref("")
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
const simError = ref("")
const simMetrics = shallowRef<Record<string, unknown> | null>(null)
const simRunId = ref("")
const models = shallowRef<ModelInfo[]>([])
const modelId = ref("")
const modelOptions = computed(() =>
  models.value.map((m) => ({ value: m.id, label: m.name || m.id })),
)

const busy = computed(() => lab.busy || screenBusy.value || simBusy.value)
const ready = computed(() => lab.readiness)
const sum = computed(() => lab.summary)

const trainSummary = computed(() => summarizeJobLogs(jobs.logLines))
const trainPoints = computed(() => trainSummary.value.points)

const stepOk = computed(() =>
  canLeaveStep(step.value, {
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
  await ensureTickersCached(lab.tickers, {
    lookback_days: lab.lookbackDays,
    interval: 10,
    source: "moex",
  })
}

function toggleScreenTicker(t: string) {
  const u = t.toUpperCase()
  if (lab.tickers.includes(u)) lab.tickers = lab.tickers.filter((x) => x !== u)
  else lab.tickers = [...lab.tickers, u]
}

async function runMoexScreen() {
  screenBusy.value = true
  screenError.value = ""
  try {
    const res = await api.pipelineScreen({
      top_n: screenTopN.value,
      interval: screenInterval.value,
      min_valtoday: screenMinVal.value,
      min_bars: screenInterval.value === "1d" ? 60 : 80,
      force_board: true,
      apply: false,
    })
    screenRows.value = (res.screen || []) as ScreenRow[]
    const picked = (res.tickers || []).map(String)
    if (picked.length >= 2) lab.tickers = picked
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
  try {
    await api.pipelineApply({
      tickers: [...lab.tickers],
      also_watch: false,
      default_signal: labAlgo.value === "note_torch" ? "note_torch" : "alpha",
    })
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

async function startTrain() {
  if (busy.value || lab.tickers.length < 2) return
  chartTab.value = "train"
  if (labAlgo.value === "note_torch") {
    // Best study: BC→RPPO on 5 tickers (holdout ~+42.7%)
    const tickers =
      lab.tickers.length >= 2 ? [...lab.tickers] : [...NOTE_TORCH_5]
    jobs.clearLogs()
    await jobs.start("train_note_torch", {
      tickers,
      experiment_dir: "experiments/study_note_torch_5",
    })
    return
  }
  try {
    await ensureTrainData()
  } catch {
    /* use cache */
  }
  await lab.startPipeline()
}

async function startWfOnly() {
  if (busy.value || lab.tickers.length < 2) return
  if (labAlgo.value === "note_torch") {
    // note_torch считает holdout внутри run.py
    step.value = 3
    return
  }
  chartTab.value = "quality"
  await lab.startWalkForward()
}

async function loadModels() {
  try {
    models.value = await api.listModels("alpha")
    if (!modelId.value && models.value.length) modelId.value = models.value[0].id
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
  if (!modelId.value) {
    simError.value = "Выберите сохранённую модель"
    return
  }
  simBusy.value = true
  simError.value = ""
  simMetrics.value = null
  try {
    const m = models.value.find((x) => x.id === modelId.value)
    const res = await api.autoLiveSimulate({
      date_from: simFrom.value,
      date_to: simTo.value,
      model: m?.path || m?.id || modelId.value || undefined,
      tickers: [...lab.tickers],
      signal: "alpha",
      lookback_days: lab.lookbackDays,
      auto_leverage: true,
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
  const n = typeof v === "number" ? v : Number(v)
  if (!Number.isFinite(n)) return "—"
  if (key === "ret" || key === "max_dd") return `${(n * 100).toFixed(1)}%`
  if (key === "sharpe") return n.toFixed(2)
  return String(Math.round(n))
}

async function squeezeRl() {
  await rl.squeezeJuice()
}

onMounted(async () => {
  await Promise.all([lab.init(), rl.init()])
  await loadModels()
  if (jobs.running) chartTab.value = "train"
  try {
    const s = sessionStorage.getItem("traider.lab.step")
    if (s) step.value = clampStep(Number(s) as WizardStep)
    const a = sessionStorage.getItem("traider.lab.algo")
    if (a === "alpha" || a === "note_torch") labAlgo.value = a
    if (labAlgo.value === "note_torch" && lab.tickers.length < 2) {
      lab.tickers = [...NOTE_TORCH_5]
    }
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
  if (a === "note_torch" && lab.tickers.length < 2) {
    lab.tickers = [...NOTE_TORCH_5]
  }
})

watch(step, (s) => {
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
      <div class="grid min-w-[320px] flex-1 grid-cols-3 gap-3 sm:max-w-xl" data-testid="lab-metrics">
        <Stat
          label="WF Sharpe"
          :value="formatSharpe(sum?.blend_sharpe ?? sum?.mean_sharpe)"
          :tone="tone(sum?.blend_sharpe ?? sum?.mean_sharpe)"
          :hint="
            sum?.blend_sharpe != null
              ? `blend ${formatSharpe(sum.blend_sharpe)} · alpha ${formatSharpe(sum.mean_sharpe)}`
              : sum?.n_folds
                ? `${sum.n_folds} тест. месяцев`
                : 'ещё нет WF'
          "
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

    <div class="grid grid-cols-2 gap-1 rounded-md border border-border p-1 sm:grid-cols-4 lg:max-w-3xl" data-testid="wizard-steps">
      <button
        v-for="s in WIZARD_STEPS"
        :key="s.id"
        type="button"
        class="rounded px-2 py-1.5 text-center transition-colors"
        :data-testid="`wizard-step-${s.id}`"
        :class="step === s.id ? 'bg-primary/15 text-primary' : 'text-muted-foreground'"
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
          <p v-if="screenError" class="mb-2 text-xs text-destructive">{{ screenError }}</p>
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
            :lookback-days="lab.lookbackDays"
            :interval="10"
            label="Или вручную"
            hint="Нужно ≥2 бумаги. Клик по строке таблицы тоже переключает выбор."
          />
        </Panel>

        <Panel v-else-if="step === 2" title="2 · Окно оценки" data-testid="wizard-panel-2">
          <div class="space-y-3">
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
                  min="0"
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
              Окно июнь–дек 2026 уже «сожжено» отбором. Чистая проверка — nested WF до 2026-06 и paper вперёд.
            </p>
            <Button type="button" variant="secondary" size="sm" data-testid="time-auto" @click="applyAutoOptimum">
              <Sparkles class="h-3.5 w-3.5" /> Авто-окно (1500д / h54)
            </Button>
          </div>
        </Panel>

        <Panel
          v-else-if="step === 3"
          :title="labAlgo === 'note_torch' ? '3 · Обучение' : '3 · Обучение'"
          data-testid="wizard-panel-3"
        >
          <template v-if="labAlgo === 'note_torch'">
            <p class="mb-3 text-[11px] text-muted-foreground">
              Сначала модель учится выжимать доход по выбранным бумагам, затем —
              не отдавать депозит на своих ошибках. Число бумаг любое от 2.
            </p>
            <div class="mt-3 flex flex-wrap items-center gap-2">
              <Button
                size="sm"
                :disabled="busy || lab.tickers.length < 2"
                data-testid="start-train"
                @click="startTrain"
              >
                <Play class="h-3.5 w-3.5" />
                Обучить · {{ lab.tickers.length }} бумаг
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
                Учитывать волатильность в метках
              </label>
              <p>Обучение → проверка на истории → симуляция.</p>
            </div>

            <div class="mt-3 flex flex-wrap items-center gap-2">
              <Button
                size="sm"
                :disabled="busy || lab.tickers.length < 2"
                data-testid="start-train"
                @click="startTrain"
              >
                <Play class="h-3.5 w-3.5" />
                Обучить · {{ lab.tickers.length }}
              </Button>
              <Button
                type="button"
                variant="outline"
                size="sm"
                :disabled="busy || lab.tickers.length < 2"
                data-testid="start-wf"
                @click="startWfOnly"
              >
                <LineChart class="h-3.5 w-3.5" />
                Только WF
              </Button>
              <span class="text-[11px] text-muted-foreground">{{ lab.tickers.length }} бумаг · h{{ lab.horizon }}</span>
            </div>
            <p v-if="sum?.blend_sharpe != null" class="mt-2 text-[11px] text-muted-foreground">
              Blend с трендом (equal risk): Sharpe
              <span class="font-medium text-foreground">{{ formatSharpe(sum.blend_sharpe) }}</span>
              <span v-if="sum.blend_criterion"> · гейт ≥1 ✓</span>
            </p>
          </template>
        </Panel>

        <Panel v-else title="4 · Симуляция по датам" data-testid="wizard-panel-4">
          <p class="mb-3 text-[11px] text-muted-foreground">
            Проверка стратегии на выбранных датах. Живая работа — в «Торговле».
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
              После обучения итог (доход и просадка) появится в журнале задачи.
            </p>
            <label class="text-[10px] uppercase text-muted-foreground">
              С
              <Input v-model="simFrom" type="date" class="mt-1" data-testid="lab-sim-from" />
            </label>
            <label class="text-[10px] uppercase text-muted-foreground">
              По
              <Input v-model="simTo" type="date" class="mt-1" data-testid="lab-sim-to" />
            </label>
          </div>
          <div class="mt-3 flex flex-wrap items-center gap-2">
            <Button
              size="sm"
              :disabled="simBusy || lab.tickers.length < 2"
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

          <div class="mt-4 border-t border-border pt-3">
            <p class="mb-2 text-[11px] text-muted-foreground">
              После RL-sweep: выжать соки — best.json, рецепт для торговли, backtest лучшего.
            </p>
            <div class="flex flex-wrap items-center gap-2">
              <Button
                type="button"
                size="sm"
                variant="secondary"
                :disabled="rl.squeezeBusy || rl.busy"
                data-testid="lab-rl-squeeze"
                @click="squeezeRl"
              >
                <Droplets class="h-3.5 w-3.5" />
                {{ rl.squeezeBusy ? "Выжимаем…" : "Выжать RL" }}
              </Button>
              <span v-if="rl.board.length" class="text-[11px] text-muted-foreground">
                {{ rl.board.length }} RL · best {{ rl.best?.ticker || "—" }}
              </span>
            </div>
            <p v-if="rl.error" class="mt-2 text-xs text-destructive">{{ rl.error }}</p>
            <ul
              v-if="rl.squeezeResult?.next_steps"
              class="mt-2 list-inside list-disc text-[11px] text-muted-foreground"
            >
              <li v-for="(s, i) in (rl.squeezeResult.next_steps as string[])" :key="i">{{ s }}</li>
            </ul>
          </div>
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
        <Panel title="Качество обучения" body-class="!pt-2">
          <div class="mb-2 flex flex-wrap gap-1 border-b border-border pb-2">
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

          <div v-if="chartTab === 'quality'" class="space-y-4">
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

          <div v-else-if="chartTab === 'train'" class="space-y-3">
            <div>
              <p class="mb-1 text-[10px] uppercase tracking-wide text-muted-foreground">
                Живой лог · validation (если есть точки агентов) / прогресс job
              </p>
              <TrainProgressChart :points="trainPoints" metric="val" :height="170" />
            </div>
            <div
              v-if="lab.quality?.charts.cv_rank_ics?.length"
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
              Запустите обучение — здесь появится лог LightGBM / WF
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

        <Panel title="Тестовые месяцы WF" body-class="!p-0" data-testid="lab-board">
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
        <p v-if="lab.error" class="text-sm text-destructive">{{ lab.error }}</p>
      </div>
    </div>
  </div>
</template>
