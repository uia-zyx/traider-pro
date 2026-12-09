<script setup lang="ts">
import { computed, defineAsyncComponent, onMounted, ref, shallowRef, watch } from "vue"
import { ChevronLeft, ChevronRight, RotateCcw, RefreshCw } from "lucide-vue-next"
import { RouterLink, useRoute, useRouter } from "vue-router"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import YearTarget from "@/components/training/YearTarget.vue"
import NoteTrainingReport from "@/components/training/NoteTrainingReport.vue"
import LabAlphaTraining from "@/components/training/LabAlphaTraining.vue"
import LabNoteTraining from "@/components/training/LabNoteTraining.vue"
import LabAlphaSimulation from "@/components/training/LabAlphaSimulation.vue"
import LabTrainingLog from "@/components/training/LabTrainingLog.vue"
import LabCrossSectionalTraining from "@/components/training/LabCrossSectionalTraining.vue"
import { CROSS_SECTIONAL_MAX_TICKERS, CROSS_SECTIONAL_MOEX_TICKERS, crossSectionalJobTickers, crossSectionalTickers, crossSectionalUniverseError, isCrossSectionalJob, matchesCrossSectionalTickers } from "@/lib/crossSectional"
import { jobStatusLabel } from "@/lib/jobPresentation"
import JobStrip from "@/components/desk/JobStrip.vue"
import DataTable from "@/components/desk/DataTable.vue"
import Select from "@/components/ui/Select.vue"
import ReadinessGauge from "@/components/charts/ReadinessGauge.vue"
import BarStripChart from "@/components/charts/BarStripChart.vue"
import TickerPicker from "@/components/TickerPicker.vue"
import { api, type JobType } from "@/lib/api"
import { num, pct, tone } from "@/lib/format"
import { formatIc, formatSharpe } from "@/lib/labQuality"
import { ensureTickersCached } from "@/lib/marketData"
import {
  clampStep,
  type WizardStep,
} from "@/lib/trainWizard"
import { useJobsStore } from "@/stores/jobs"
import { useLabStore } from "@/stores/lab"

const LabCrossSectionalReport = defineAsyncComponent(() => import("@/components/training/LabCrossSectionalReport.vue"))
const RlLabStages = defineAsyncComponent(() => import("@/components/training/RlLabStages.vue"))

const route = useRoute()
const router = useRouter()
const jobs = useJobsStore()
const lab = useLabStore()

const step = ref<WizardStep>(1)
const showLog = ref(false)

type LabAlgo = "cross_sectional" | "alpha" | "note_torch" | "rl"
const ALGORITHM_DRAFT_KEY = "traider.lab.algo.v2"
const NOTE_TORCH_5 = ["MTLR", "AFKS", "MAGN", "RUAL", "AFLT"] as const
const labAlgo = ref<LabAlgo>("cross_sectional")
const algoOptions = [
  { id: "cross_sectional", title: "Кросс-секционная модель", description: "Сравнивает 15–30 акций на общих торговых датах и формирует портфель." },
  { id: "alpha", title: "LightGBM", description: "Ранжирует акции и проверяет результат по последовательным периодам." },
  { id: "note_torch", title: "NoteTorch", description: "Обучает торговую политику и проверяет её на отложенных данных." },
  { id: "rl", title: "RL", description: "Сравнивает торговых агентов на выбранных акциях." },
] as const
const crossSectional = computed(() => labAlgo.value === "cross_sectional")
const researchOpen = ref(false)
const alpha = computed(() => labAlgo.value === "alpha")
const note = computed(() => labAlgo.value === "note_torch")
const rl = computed(() => labAlgo.value === "rl")
const supervisedAlgo = computed(() => note.value ? "note_torch" : "alpha")
const algoName = computed(() => algoOptions.find(({ id }) => id === labAlgo.value)?.title ?? "Кросс-секционная модель")
const steps = [
  { id: 1, title: "Акции" },
  { id: 2, title: "Алгоритм" },
  { id: 3, title: "Обучение" },
  { id: 4, title: "Симуляция" },
  { id: 5, title: "Торговля" },
] as const
const nextLabels = ["К алгоритму", "К обучению", "К симуляции", "К торговле"] as const

const screenBusy = ref(false)
const savingPrefs = ref(false)
const tradeError = ref("")
const savedTickerKey = ref<string | null>(null)
const alphaRun = shallowRef<{ id: string; modelId: string; tickers: string[] } | null>(null)
const tickerKey = (tickers: string[]) => [...tickers].sort().join(",")
const listSaved = computed(() => savedTickerKey.value === tickerKey(lab.tickers))
const canOpenAuto = computed(() => !crossSectional.value && lab.tickers.length > 0 && listSaved.value && !savingPrefs.value)
const selectedTradeModel = computed(() => alpha.value && alphaRun.value && tickerKey(alphaRun.value.tickers) === tickerKey(lab.tickers) ? alphaRun.value.modelId : undefined)
const tradeAutoLocation = computed(() => ({
  path: "/trade",
  query: { mode: "auto", signal: "alpha", model: selectedTradeModel.value },
}))
const screenError = ref("")
const importError = ref("")
const importingTickers = ref(false)
const screenMessage = ref("")
const preparing = ref(false)
const trainError = ref("")
const screenInterval = ref<"1h" | "1d">("1d")
const screenTopN = ref(15)
const screenMinVal = ref(5_000_000)
type ScreenRow = {
  ticker: string
  name?: string
  score?: number | null
  chg_pct?: number | null
  valtoday?: number | null
  rv?: number | null
}
const screenRows = ref<ScreenRow[]>([])

const screenCols = [
  { key: "pick", label: "Выбор" },
  { key: "ticker", label: "Тикер" },
  { key: "name", label: "Название" },
  { key: "score", label: "Оценка" },
  { key: "chg", label: "Δ%" },
  { key: "val", label: "Оборот" },
  { key: "rv", label: "RV" },
]

const screenTable = computed(() =>
  screenRows.value.map((r) => ({
    ...r,
    pick: lab.tickers.includes(r.ticker),
    name: r.name || r.ticker,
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
  { value: "1h", label: "1 час" },
  { value: "1d", label: "1 день" },
]

const busy = computed(() => lab.busy || preparing.value)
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
const windowError = computed(() => {
  if (!Number.isInteger(lab.holdoutMonths) || lab.holdoutMonths < 1) return "Укажите хотя бы 1 месяц отложенного теста."
  if (!Number.isInteger(lab.lookbackDays) || lab.lookbackDays < 60) return "Укажите хотя бы 60 дней истории."
  if (lab.lookbackDays <= lab.holdoutMonths * 31 + 30) return "Увеличьте историю или сократите отложенный тест."
  if (alpha.value && (!Number.isInteger(lab.horizon) || lab.horizon < 6)) return "Укажите горизонт от 6 баров."
  return ""
})
const crossUniverseError = computed(() => crossSectionalUniverseError(lab.tickers))
const minTickers = computed(() => rl.value ? 1 : 2)
const enoughTickers = computed(() => lab.tickers.length >= minTickers.value)
const canTrain = computed(() => enoughTickers.value && !windowError.value)
const stepOk = computed(() => {
  if (step.value === 1) return lab.tickers.length > 0 && !importingTickers.value
  if (step.value === 2) return crossSectional.value ? !crossUniverseError.value : enoughTickers.value && (rl.value || !windowError.value)
  return true
})
const jobTypes = computed<readonly JobType[]>(() => crossSectional.value ? ["train_sdk"] : alpha.value ? ["train_alpha_rank", "nested_wf_rank"] : note.value ? ["train_note_torch"] : ["train_rl_sweep", "backtest_rl"])
const latestTraining = computed(() => {
  const key = tickerKey(lab.tickers)
  return jobs.jobs.find((job) => jobTypes.value.includes(job.type) && Array.isArray(job.config?.tickers) && tickerKey(job.config.tickers.map(String)) === key)
})
const matchingJob = computed(() => {
  const job = jobs.running ?? jobs.active
  if (crossSectional.value) return !!job && isCrossSectionalJob(job) && matchesCrossSectionalTickers(crossSectionalJobTickers(job), lab.tickers)
  return !!job && jobTypes.value.includes(job.type)
})
watch(() => jobs.running?.id, (id) => {
  if (id && matchingJob.value) showLog.value = true
})

function goToStep(target: WizardStep) {
  step.value = target
  if (typeof route.query.step === "string" && route.query.step !== String(target)) {
    void router.replace({ query: { ...route.query, step: String(target) } })
  }
}

function chooseAlgorithm(algo: LabAlgo) {
  labAlgo.value = algo
  if (typeof route.query.algo === "string" && route.query.algo !== algo) {
    void router.replace({ query: { ...route.query, algo } })
  }
}

function next() {
  if (stepOk.value) goToStep(clampStep(step.value + 1))
}

function back() {
  goToStep(clampStep(step.value - 1))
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
  else if (!crossSectional.value || lab.tickers.length < CROSS_SECTIONAL_MAX_TICKERS) lab.tickers = [...lab.tickers, u]
}

function chooseScreened() {
  const tickers = screenRows.value.map((row) => row.ticker)
  lab.tickers = crossSectional.value ? crossSectionalTickers(tickers.slice(0, CROSS_SECTIONAL_MAX_TICKERS)) : tickers
}

async function runMoexScreen() {
  if (screenBusy.value) return
  screenError.value = ""
  screenMessage.value = ""
  if (!Number.isInteger(screenTopN.value) || screenTopN.value < 3 || screenTopN.value > 60) {
    screenError.value = "Укажите от 3 до 60 бумаг для скрининга."
    return
  }
  if (!Number.isFinite(screenMinVal.value) || screenMinVal.value < 0) {
    screenError.value = "Минимальный оборот должен быть числом от нуля."
    return
  }
  screenBusy.value = true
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

async function saveTradeTickers() {
  if (!lab.tickers.length || savingPrefs.value) return
  const tickers = [...lab.tickers]
  savingPrefs.value = true
  tradeError.value = ""
  try {
    await api.savePlatformPrefs({ trade_tickers: tickers })
    savedTickerKey.value = tickerKey(tickers)
  } catch (issue) {
    tradeError.value = issue instanceof Error ? issue.message : String(issue)
  } finally {
    savingPrefs.value = false
  }
}

async function runTraining(walkForwardOnly = false) {
  if (busy.value || !canTrain.value || rl.value || crossSectional.value) return
  preparing.value = true
  trainError.value = ""
  showLog.value = true
  try {
    await ensureTrainData()
    if (labAlgo.value === "note_torch") {
      await jobs.start("train_note_torch", {
        tickers: [...lab.tickers],
        holdout_months: lab.holdoutMonths,
      })
    } else {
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

async function importSavedTickers() {
  if (route.query.universe !== "saved" || importingTickers.value) return
  const origin = route.path
  importingTickers.value = true
  importError.value = ""
  try {
    const prefs = await api.platformPrefs()
    if (route.path !== origin || route.query.universe !== "saved") return
    lab.tickers = [...prefs.trade_tickers]
    savedTickerKey.value = tickerKey(prefs.trade_tickers)
    step.value = 1
    screenMessage.value = lab.tickers.length ? "Загружен список бумаг из терминала." : "Список бумаг в терминале пуст."
    const query = { ...route.query }
    delete query.universe
    if (typeof query.step === "string") query.step = "1"
    await router.replace({ path: route.path, query })
  } catch (issue) {
    importError.value = issue instanceof Error ? issue.message : String(issue)
  } finally {
    importingTickers.value = false
  }
}

onMounted(() => {
  try {
    const savedStep = route.query.step ?? sessionStorage.getItem("traider.lab.step")
    if (savedStep) step.value = clampStep(Number(savedStep))
    const algo = route.query.algo ?? sessionStorage.getItem(ALGORITHM_DRAFT_KEY)
    if (algoOptions.some(({ id }) => id === algo)) labAlgo.value = algo as LabAlgo
  } catch {
    /* Session storage may be unavailable. */
  }
  void lab.init()
  void loadScreen()
  void importSavedTickers()
})

watch(() => route.query.universe, () => void importSavedTickers())
watch(() => route.query.algo, (algo) => {
  if (algoOptions.some(({ id }) => id === algo)) labAlgo.value = algo as LabAlgo
})
watch(() => route.query.step, (stepQuery) => {
  if (typeof stepQuery === "string") step.value = clampStep(Number(stepQuery))
})

watch(labAlgo, (a) => {
  researchOpen.value = a !== "cross_sectional"
  if (!matchingJob.value) showLog.value = false
  screenMessage.value = ""
  try {
    sessionStorage.setItem(ALGORITHM_DRAFT_KEY, a)
  } catch {
    /* ignore */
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
  <div class="flex w-full flex-col gap-4 pb-8" data-testid="lab-wizard">
    <header>
      <h1 class="text-xl font-semibold tracking-tight">Лаборатория</h1>
      <p class="mt-1 text-sm text-muted-foreground">Выберите акции и алгоритм, обучите модель и проверьте её перед переходом в терминал.</p>
    </header>

    <p v-if="importError" class="text-xs text-destructive" role="alert">Список терминала недоступен. {{ importError }}</p>

    <nav class="grid grid-cols-2 gap-1 rounded-md border border-border p-1 sm:grid-cols-5" data-testid="wizard-steps" aria-label="Шаги лаборатории">
      <button
        v-for="entry in steps"
        :key="entry.id"
        type="button"
        class="min-h-10 rounded px-2 py-1.5 text-center text-xs font-medium transition-colors hover:bg-muted/30 focus-visible:ring-2 focus-visible:ring-ring"
        :data-testid="`wizard-step-${entry.id}`"
        :class="step === entry.id ? 'bg-primary/15 text-primary' : 'text-muted-foreground'"
        :aria-current="step === entry.id ? 'step' : undefined"
        :disabled="preparing"
        @click="goToStep(entry.id)"
      >
        {{ entry.id }}. {{ entry.title }}
      </button>
    </nav>

    <div class="grid items-start gap-4" :class="rl || crossSectional ? '' : 'xl:grid-cols-2'">
      <div class="flex min-w-0 flex-col gap-3">
        <Panel v-if="step === 1" title="Акции для обучения" data-testid="wizard-panel-1">
          <div class="space-y-3">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <p class="text-sm font-medium">Выбрано {{ lab.tickers.length }}</p>
              <Button v-if="crossSectional" type="button" size="sm" variant="outline" :disabled="importingTickers" @click="lab.tickers = [...CROSS_SECTIONAL_MOEX_TICKERS]">
                Набор MOEX · {{ CROSS_SECTIONAL_MOEX_TICKERS.length }} акции
              </Button>
            </div>
            <TickerPicker
              v-model="lab.tickers"
              :auto-defaults="false"
              :max="crossSectional ? CROSS_SECTIONAL_MAX_TICKERS : 0"
              :enable-fetch="!crossSectional"
              :lookback-days="Number(lab.lookbackDays) || 1500"
              :interval="10"
              label="Список обучения"
              :hint="crossSectional ? 'Для основной модели выберите 15–30 разных акций MOEX.' : 'Выберите акции для исследования. Минимум зависит от алгоритма.'"
            />
            <p v-if="importingTickers" class="text-xs text-muted-foreground" role="status">Загружаем список…</p>
            <p v-if="screenError" class="text-xs text-destructive" role="alert">{{ screenError }}</p>
            <details class="rounded-md border border-border px-3 py-2.5">
              <summary class="cursor-pointer text-sm font-medium">Автоподбор на MOEX</summary>
              <div class="mt-3 space-y-3">
                <details class="rounded-md border border-border px-3 py-2">
                  <summary class="cursor-pointer text-xs font-medium">Параметры отбора · {{ screenTopN }} бумаг</summary>
                  <div class="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-3">
                    <label class="text-xs text-muted-foreground">
                      Интервал свечей
                      <Select v-model="screenInterval" :options="intervalOptions" placeholder="Интервал свечей" class="mt-1" :disabled="screenBusy" />
                    </label>
                    <label class="text-xs text-muted-foreground">
                      Число бумаг
                      <Input v-model.number="screenTopN" type="number" min="3" max="60" class="mt-1" :disabled="screenBusy" />
                    </label>
                    <label class="text-xs text-muted-foreground">
                      Мин. оборот, ₽
                      <Input v-model.number="screenMinVal" type="number" min="0" class="mt-1" :disabled="screenBusy" />
                    </label>
                  </div>
                </details>
                <div class="flex flex-wrap gap-2">
                  <Button type="button" size="sm" :disabled="screenBusy" data-testid="lab-moex-screen" @click="runMoexScreen">
                    <RefreshCw class="h-3.5 w-3.5" /> {{ screenBusy ? "Обновляем…" : "Подобрать на MOEX" }}
                  </Button>
                  <Button v-if="screenRows.length" type="button" size="sm" variant="outline" @click="chooseScreened">
                    Выбрать все из таблицы
                  </Button>
                </div>
                <p v-if="screenMessage" class="text-xs text-muted-foreground" role="status">{{ screenMessage }}</p>
                <DataTable v-if="screenTable.length" class="max-h-64" :columns="screenCols" :rows="screenTable" dense data-testid="lab-screen-table">
                  <template #cell-pick="{ row, value }">
                    <input type="checkbox" :checked="value === true" :disabled="crossSectional && value !== true && lab.tickers.length >= CROSS_SECTIONAL_MAX_TICKERS" :aria-label="`Выбрать ${row.ticker}`" @change="toggleScreenTicker(String(row.ticker))" />
                  </template>
                </DataTable>
              </div>
            </details>
            <p v-if="!lab.tickers.length" class="text-xs text-muted-foreground">Выберите хотя бы одну акцию, чтобы перейти к алгоритмам.</p>
          </div>
        </Panel>

        <Panel v-else-if="step === 2" title="Алгоритм обучения" data-testid="wizard-panel-2">
          <div class="space-y-3">
            <fieldset class="space-y-2" data-testid="lab-algo">
              <legend class="sr-only">Алгоритм обучения</legend>
              <label class="flex cursor-pointer items-start gap-2 rounded-md border p-3" :class="crossSectional ? 'border-primary/50 bg-primary/10' : 'border-border'">
                <input type="radio" name="lab-algorithm" value="cross_sectional" :checked="crossSectional" class="mt-1 shrink-0" aria-label="Кросс-секционная модель" @change="chooseAlgorithm('cross_sectional')" />
                <span>
                  <span class="block text-sm font-medium">{{ algoOptions[0].title }}</span>
                  <span class="block text-xs text-muted-foreground">{{ algoOptions[0].description }}</span>
                </span>
              </label>
              <details class="rounded-md border border-border px-3 py-2" :open="researchOpen" @toggle="researchOpen = ($event.currentTarget as HTMLDetailsElement).open">
                <summary class="cursor-pointer text-xs font-medium">Исследовательские алгоритмы</summary>
                <div class="mt-2 grid gap-2 sm:grid-cols-3">
                  <label v-for="option in algoOptions.slice(1)" :key="option.id" class="flex min-w-0 cursor-pointer items-start gap-2 rounded-md border p-3" :class="labAlgo === option.id ? 'border-primary/50 bg-primary/10' : 'border-border'">
                    <input type="radio" name="lab-algorithm" :value="option.id" :checked="labAlgo === option.id" :aria-label="option.title" class="mt-1 shrink-0" @change="chooseAlgorithm(option.id)" />
                    <span>
                      <span class="block text-sm font-medium">{{ option.title }}</span>
                      <span class="block text-xs text-muted-foreground">{{ option.description }}</span>
                    </span>
                  </label>
                </div>
              </details>
            </fieldset>
            <RouterLink :to="{ name: 'training-algorithms' }" class="inline-block text-xs text-primary hover:underline">
              Расширения SDK и параметры алгоритмов
            </RouterLink>
            <p v-if="crossSectional && crossUniverseError" class="text-xs text-destructive" role="alert">
              {{ crossUniverseError }} <button type="button" class="text-primary underline" @click="goToStep(1)">Выбрать акции</button>
            </p>
            <p v-else-if="!crossSectional && !enoughTickers" class="text-xs text-destructive" role="alert">
              {{ algoName }} требует {{ minTickers === 1 ? "хотя бы одну акцию" : "хотя бы две акции" }}.
              <button type="button" class="text-primary underline" @click="goToStep(1)">Выбрать акции</button>
            </p>
            <Button v-if="crossSectional && crossUniverseError" type="button" size="sm" variant="outline" :disabled="importingTickers" @click="lab.tickers = [...CROSS_SECTIONAL_MOEX_TICKERS]">
              Набор MOEX · {{ CROSS_SECTIONAL_MOEX_TICKERS.length }} акции
            </Button>
            <Button v-if="note" type="button" size="sm" variant="outline" @click="lab.tickers = [...NOTE_TORCH_5]">
              Стандартный набор NoteTorch
            </Button>
            <details v-if="alpha || note" class="rounded-md border border-border px-3 py-2" :open="windowError ? true : undefined">
              <summary class="cursor-pointer text-xs font-medium">Настройки окна · {{ lab.holdoutMonths }} мес. теста</summary>
              <div class="mt-3 space-y-3">
                <div class="grid grid-cols-2 gap-3">
                  <label class="text-xs text-muted-foreground">
                    {{ alpha ? "История, дней" : "Загрузка истории, дней" }}
                    <Input v-model.number="lab.lookbackDays" type="number" min="60" class="mt-1" data-testid="lookback-days" />
                  </label>
                  <label class="text-xs text-muted-foreground">
                    Тест, месяцев
                    <Input v-model.number="lab.holdoutMonths" type="number" min="1" class="mt-1" data-testid="holdout-months" />
                  </label>
                  <label v-if="alpha" class="text-xs text-muted-foreground">
                    Горизонт, баров
                    <Input v-model.number="lab.horizon" type="number" min="6" class="mt-1" data-testid="horizon-bars" />
                  </label>
                </div>
                <p v-if="windowError" class="text-xs text-destructive" role="alert">{{ windowError }}</p>
                <p v-else class="text-xs text-muted-foreground">
                  {{ alpha ? "Walk-forward обучает и проверяет модель последовательно на разных участках истории." : "Для проверки годовой цели используйте 12 месяцев теста. NoteTorch обучается на доступной истории выбранных акций." }}
                </p>
                <label v-if="alpha" class="flex items-center gap-2 text-sm">
                  <input v-model="lab.volScale" type="checkbox" class="rounded border-border" data-testid="vol-scale" />
                  Корректировать метки walk-forward на волатильность
                </label>
                <Button type="button" variant="outline" size="sm" data-testid="time-auto" @click="lab.applyAutoOptimum()">
                  <RotateCcw class="h-3.5 w-3.5" /> Восстановить параметры окна
                </Button>
              </div>
            </details>
            <p v-else-if="rl" class="text-xs text-muted-foreground">Параметры агентов и торговых издержек доступны на шаге обучения.</p>
          </div>
        </Panel>

        <Panel v-else-if="step === 3 && (alpha || note)" :title="`Обучение · ${algoName}`" data-testid="wizard-panel-3">
          <div class="space-y-3">
            <p class="break-words text-sm">{{ lab.tickers.join(", ") || "Бумаги не выбраны" }}</p>
            <p v-if="!enoughTickers" class="text-xs text-muted-foreground">
              <button type="button" class="text-primary underline" @click="goToStep(1)">Выберите хотя бы две акции</button>.
            </p>
            <p v-else-if="windowError" class="text-xs text-destructive" role="alert">
              {{ windowError }} <button type="button" class="text-primary underline" @click="goToStep(2)">Настроить окно</button>
            </p>
            <p v-else-if="latestTraining" class="text-xs text-muted-foreground" role="status">Последняя задача для этих акций · {{ jobStatusLabel[latestTraining.status] }}</p>
            <LabAlphaTraining
              v-if="alpha"
              :holdout-months="lab.holdoutMonths" :lookback-days="lab.lookbackDays" :horizon="lab.horizon"
              :disabled="busy || !canTrain" :preparing="preparing"
              @train="runTraining()" @validate="runTraining(true)"
            />
            <LabNoteTraining
              v-else
              :holdout-months="lab.holdoutMonths" :disabled="busy || !canTrain" :preparing="preparing"
              @train="runTraining()"
            />
            <p v-if="trainError" class="text-xs text-destructive" role="alert">{{ trainError }}</p>
          </div>
        </Panel>

        <Panel v-if="crossSectional && step === 3" :title="`Обучение · ${algoName}`" data-testid="wizard-panel-3">
          <p class="mb-3 break-words text-sm">{{ crossSectionalTickers(lab.tickers).join(", ") || "Акции не выбраны" }}</p>
          <LabCrossSectionalTraining :tickers="lab.tickers" @pick-tickers="goToStep(1)" />
        </Panel>
        <div v-if="rl && step === 3" data-testid="wizard-panel-3">
          <RlLabStages mode="train" :tickers="lab.tickers" />
        </div>
        <Panel v-show="step === 4 && alpha" title="Симуляция LightGBM" :data-testid="alpha ? 'wizard-panel-4' : undefined">
          <LabAlphaSimulation :active="step === 4 && alpha" :tickers="lab.tickers" :lookback-days="lab.lookbackDays" @completed="alphaRun = $event" />
        </Panel>
        <div v-if="note" v-show="step === 4" data-testid="note-final-report" class="space-y-2">
          <p class="text-xs text-muted-foreground">NoteTorch здесь проверяет сохранённый прогон на его отложенном периоде. Длительность этого периода задаётся при выборе алгоритма.</p>
          <NoteTrainingReport :tickers="lab.tickers" />
        </div>
        <div v-if="rl && step === 4" data-testid="wizard-panel-4">
          <RlLabStages mode="simulation" :tickers="lab.tickers" />
        </div>
        <div v-if="crossSectional && step === 4" data-testid="wizard-panel-4">
          <LabCrossSectionalReport :tickers="lab.tickers" @train="goToStep(3)" />
        </div>
        <Panel v-if="step === 5" title="Торговля" data-testid="wizard-panel-5">
          <div class="space-y-4">
            <div>
              <p class="text-sm font-medium">Акции для терминала</p>
              <p class="mt-1 break-words text-xs text-muted-foreground">{{ lab.tickers.join(", ") || "Акции не выбраны" }}</p>
              <p v-if="!lab.tickers.length" class="mt-2 text-xs text-muted-foreground">
                <button type="button" class="text-primary underline" @click="goToStep(1)">Выберите акции</button>, чтобы передать список в терминал.
              </p>
              <Button type="button" size="sm" variant="outline" class="mt-2" :disabled="savingPrefs || listSaved || !lab.tickers.length" data-testid="lab-apply-pipeline" @click="saveTradeTickers">
                {{ savingPrefs ? "Сохраняем…" : listSaved ? "Список сохранён" : "Сохранить список в терминал" }}
              </Button>
              <p v-if="tradeError" class="mt-2 text-xs text-destructive" role="alert">{{ tradeError }}</p>
              <p v-else-if="listSaved" class="mt-2 text-xs text-muted-foreground" role="status">Терминал получит сохранённый список.</p>
            </div>
            <div class="grid gap-2 sm:grid-cols-2">
              <RouterLink :to="{ path: '/trade', query: { mode: 'manual' } }" class="rounded-md border border-border p-3 hover:border-primary focus-visible:ring-2 focus-visible:ring-ring" data-testid="lab-trade-manual">
                <span class="block text-sm font-medium text-primary">Ручная торговля</span>
                <span class="mt-1 block text-xs text-muted-foreground">Выберите акцию и самостоятельно подготовьте заявку.</span>
              </RouterLink>
              <RouterLink v-if="canOpenAuto" :to="tradeAutoLocation" class="rounded-md border border-border p-3 hover:border-primary focus-visible:ring-2 focus-visible:ring-ring" data-testid="lab-trade-auto">
                <span class="block text-sm font-medium text-primary">Автоматическая торговля</span>
                <span class="mt-1 block text-xs text-muted-foreground">{{ selectedTradeModel ? "Открыть настройки с моделью LightGBM из симуляции." : "Выберите сохранённую LightGBM и настройте запуск в терминале." }}</span>
              </RouterLink>
              <div v-else class="rounded-md border border-border p-3">
                <Button type="button" size="sm" variant="outline" disabled data-testid="lab-trade-auto">Автоматическая торговля</Button>
                <p class="mt-1 text-xs text-muted-foreground">
                  {{ crossSectional ? "Кросс-секционная модель доступна для обучения и симуляции. В терминал передаётся список акций для ручной торговли." : "Сначала сохраните выбранные акции в терминал." }}
                </p>
              </div>
            </div>
            <p v-if="!alpha && !crossSectional" class="text-xs text-muted-foreground">В терминал переносится список акций. {{ algoName }} используется здесь для исследования.</p>
          </div>
        </Panel>

        <div class="flex gap-2">
          <Button type="button" variant="outline" size="sm" :disabled="step === 1 || preparing" data-testid="wizard-back" @click="back">
            <ChevronLeft class="h-3.5 w-3.5" /> Назад
          </Button>
          <Button v-if="step < 5" type="button" size="sm" :disabled="!stepOk || preparing" data-testid="wizard-next" @click="next">
            {{ nextLabels[step - 1] }} <ChevronRight class="h-3.5 w-3.5" />
          </Button>
        </div>

        <JobStrip v-if="matchingJob" :job-types="jobTypes" />
        <p v-else-if="jobs.running" class="text-xs text-muted-foreground" role="status">Дождитесь завершения текущей задачи, чтобы запустить обучение.</p>
      </div>

      <div v-if="alpha || note" class="flex min-w-0 flex-col gap-3">
        <template v-if="alpha">
          <Panel title="Качество LightGBM">
            <div class="grid grid-cols-2 gap-2 sm:grid-cols-3" data-testid="lab-metrics">
              <Stat label="Sharpe вне обучения" :value="formatSharpe(sum?.oos_sharpe)" :tone="tone(sum?.oos_sharpe)" :hint="`${sharpeGoal} · ${sharpeStatus}`" />
              <Stat label="Rank IC" :value="formatIc(sum?.mean_test_rank_ic)" :tone="tone(sum?.mean_test_rank_ic)" hint="Тест walk-forward" />
              <Stat label="Готовность" :value="ready ? String(ready.score) : '—'" :tone="ready && ready.score >= 55 ? 'buy' : ready ? 'sell' : 'muted'" :hint="ready?.label" />
            </div>
            <p v-if="sum?.oos_days != null" class="mt-3 text-xs text-muted-foreground">
              Тест · {{ sum.oos_days }} дн. · {{ sum.oos_trades ?? '—' }} сделок · {{ sum.oos_folds ?? '—' }} периодов
            </p>
            <p v-if="lab.error" class="mt-3 text-xs text-destructive" role="alert">{{ lab.error }}</p>
            <p v-else-if="sum?.score_basis === 'legacy_research'" class="mt-3 text-xs text-muted-foreground">Обновите отчёт запуском walk-forward по текущему протоколу.</p>
            <p v-else-if="!lab.board.length" class="mt-3 text-xs text-muted-foreground">Запустите walk-forward, чтобы получить результаты по тестовым периодам.</p>
            <details v-if="lab.board.length || ready || sum?.holdout_rank_ic != null" class="mt-3 rounded-md border border-border px-3 py-2">
              <summary class="cursor-pointer text-sm font-medium">Диагностика модели</summary>
              <div class="mt-3 space-y-3">
                <ReadinessGauge v-if="ready" :score="ready.score" :label="ready.label" :detail="ready.detail" />
                <p v-if="sum?.target_min_days != null" class="text-xs text-muted-foreground">
                  Минимум для оценки Sharpe · {{ sum.target_min_days }} дн. · {{ sum.target_min_trades }} сделок · {{ sum.target_min_folds }} периодов
                </p>
                <p v-if="sum?.holdout_rank_ic != null" class="text-xs text-muted-foreground">Rank IC итогового теста {{ formatIc(sum.holdout_rank_ic) }}</p>
                <template v-if="lab.quality?.charts?.fold_sharpes?.length">
                  <p class="text-xs text-muted-foreground">Sharpe по тестовым периодам</p>
                  <BarStripChart :values="lab.quality.charts.fold_sharpes" :labels="lab.quality.charts.fold_tags" diverging :height="140" />
                </template>
                <template v-if="lab.quality?.charts?.fold_ics?.length">
                  <p class="text-xs text-muted-foreground">Rank IC по тестовым периодам</p>
                  <BarStripChart :values="lab.quality.charts.fold_ics" :labels="lab.quality.charts.fold_tags" color="#0d9488" :height="120" :format="(v) => v.toFixed(3)" />
                </template>
                <template v-if="lab.quality?.charts?.fold_rets?.length">
                  <p class="text-xs text-muted-foreground">Доходность тестовых периодов</p>
                  <BarStripChart :values="lab.quality.charts.fold_rets.map((value) => value * 100)" :labels="lab.quality.charts.fold_tags" diverging :height="140" :format="(v) => `${v.toFixed(1)}%`" />
                </template>
              </div>
            </details>
          </Panel>
          <YearTarget :metrics="sum?.trailing_year" />
          <Panel v-if="lab.board.length" title="Тестовые периоды walk-forward" data-testid="lab-board">
            <div class="max-h-[min(50vh,420px)] divide-y divide-border overflow-auto">
              <button
                v-for="row in lab.board" :key="row.id" type="button"
                class="flex min-h-11 w-full items-center justify-between gap-2 rounded px-2 py-1.5 text-left text-sm hover:bg-muted/40"
                :class="lab.selectedFold === row.id ? 'bg-primary/10 text-primary' : ''"
                :aria-pressed="lab.selectedFold === row.id"
                :data-testid="`board-row-${row.id}`" @click="lab.selectedFold = row.id"
              >
                <span>{{ row.period }}</span>
                <span class="shrink-0 text-right text-xs">
                  <span class="desk-num block font-medium" :class="tone(row.sharpe)">Sharpe {{ formatSharpe(row.sharpe) }}</span>
                  <span class="text-muted-foreground">{{ pct(row.ret) }}</span>
                </span>
              </button>
            </div>
            <div v-if="lab.selectedRow" class="mt-3 grid grid-cols-2 gap-2 border-t border-border pt-3 sm:grid-cols-4">
              <Stat label="Sharpe" :value="num(lab.selectedRow.sharpe)" :tone="tone(lab.selectedRow.sharpe)" />
              <Stat label="Макс. просадка" :value="pct(lab.selectedRow.max_dd)" />
              <Stat label="Rank IC" :value="formatIc(lab.selectedRow.test_rank_ic)" />
              <Stat label="Сделок" :value="num(lab.selectedRow.n_trades, 0)" />
            </div>
          </Panel>
        </template>
        <LabTrainingLog v-if="showLog || step === 3" :algo="supervisedAlgo" :cv-rank-ics="lab.quality?.charts?.cv_rank_ics" />
      </div>
    </div>
  </div>
</template>
