<script setup lang="ts">
import { computed, onMounted, ref, shallowRef, watch } from "vue"
import { ChevronLeft, ChevronRight, Play, RotateCcw, LineChart, RefreshCw } from "lucide-vue-next"
import { RouterLink, useRoute, useRouter } from "vue-router"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import YearTarget from "@/components/training/YearTarget.vue"
import NoteTrainingReport from "@/components/training/NoteTrainingReport.vue"
import LabAlphaSimulation from "@/components/training/LabAlphaSimulation.vue"
import LabTrainingLog from "@/components/training/LabTrainingLog.vue"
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

const route = useRoute()
const router = useRouter()
const jobs = useJobsStore()
const lab = useLabStore()

const step = ref<WizardStep>(1)
const showLog = ref(false)

type LabAlgo = "alpha" | "note_torch"
const NOTE_TORCH_5 = ["MTLR", "AFKS", "MAGN", "RUAL", "AFLT"] as const
const labAlgo = ref<LabAlgo>("alpha")
const algoOptions = [
  { value: "note_torch", label: "NoteTorch · торговая политика" },
  { value: "alpha", label: "LightGBM · ранжирование" },
]

const alpha = computed(() => labAlgo.value === "alpha")
const algoName = computed(() => alpha.value ? "LightGBM" : "NoteTorch")
const steps = computed(() => [
  { id: 1, title: "Бумаги" },
  { id: 2, title: "Окно" },
  { id: 3, title: "Обучение" },
  { id: 4, title: alpha.value ? "Симуляция" : "Отчёт" },
] as const)

const screenBusy = ref(false)
const savingPrefs = ref(false)
const screeningPending = computed(() => screenBusy.value || savingPrefs.value)
const screenError = ref("")
const importError = ref("")
const importingTickers = ref(false)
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
const enoughTickers = computed(() => lab.tickers.length >= 2)
const canTrain = computed(() => enoughTickers.value && !windowError.value)
const stepOk = computed(() => step.value === 1 ? enoughTickers.value : step.value === 2 ? !windowError.value : true)
const jobTypes = computed<readonly JobType[]>(() => alpha.value ? ["train_alpha_rank", "nested_wf_rank"] : ["train_note_torch"])
const matchingJob = computed(() => {
  const type = (jobs.running ?? jobs.active)?.type
  return type != null && jobTypes.value.includes(type)
})
watch(() => jobs.running?.id, (id) => {
  if (id && matchingJob.value) showLog.value = true
})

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
  if (screeningPending.value) return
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

async function applyScreenToPrefs() {
  if (!alpha.value || screeningPending.value) return
  if (!enoughTickers.value) {
    screenError.value = "Выберите хотя бы две бумаги."
    return
  }
  savingPrefs.value = true
  screenError.value = ""
  screenMessage.value = ""
  try {
    await api.pipelineApply({
      tickers: [...lab.tickers],
      also_watch: false,
      default_signal: "alpha",
    })
    screenMessage.value = "Бумаги и модель сохранены в настройках терминала."
  } catch (e) {
    screenError.value = e instanceof Error ? e.message : String(e)
  } finally {
    savingPrefs.value = false
  }
}

async function runTraining(walkForwardOnly = false) {
  if (busy.value || !canTrain.value) return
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
    if (!screeningPending.value) screenError.value = e instanceof Error ? e.message : String(e)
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
    step.value = 1
    screenMessage.value = lab.tickers.length ? "Загружен список бумаг из терминала." : "Список бумаг в терминале пуст."
    const query = { ...route.query }
    delete query.universe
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
    const algo = route.query.algo ?? sessionStorage.getItem("traider.lab.algo")
    if (algo === "alpha" || algo === "note_torch") labAlgo.value = algo
  } catch {
    /* Session storage may be unavailable. */
  }
  void lab.init()
  void loadScreen()
  void importSavedTickers()
})

watch(() => route.query.universe, () => void importSavedTickers())
watch(() => route.query.algo, (algo) => {
  if (algo === "alpha" || algo === "note_torch") labAlgo.value = algo
})
watch(() => route.query.step, (stepQuery) => {
  if (typeof stepQuery === "string") step.value = clampStep(Number(stepQuery))
})

watch(labAlgo, (a) => {
  if (!matchingJob.value) showLog.value = false
  screenMessage.value = ""
  try {
    sessionStorage.setItem("traider.lab.algo", a)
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
    <header class="flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 class="text-xl font-semibold tracking-tight">Лаборатория</h1>
        <p class="mt-1 text-sm text-muted-foreground">
          {{ alpha ? "LightGBM ранжирует бумаги. Результат проверяется на последовательных тестовых периодах." : "NoteTorch учится выбирать позиции. Итоговый отчёт строится на отложенных данных." }}
        </p>
      </div>
      <div class="flex flex-wrap items-end gap-3">
        <label class="min-w-0 text-xs text-muted-foreground">
          Модель
          <Select v-model="labAlgo" :options="algoOptions" placeholder="Модель обучения" class="mt-1" data-testid="lab-algo" :disabled="preparing || screeningPending" />
        </label>
        <RouterLink to="/rl" class="self-center text-sm font-medium text-primary hover:underline">Обучение RL</RouterLink>
      </div>
    </header>

    <p v-if="importError" class="text-xs text-destructive" role="alert">Список терминала недоступен. {{ importError }}</p>

    <nav class="grid grid-cols-2 gap-1 rounded-md border border-border p-1 min-[360px]:grid-cols-4 lg:max-w-3xl" data-testid="wizard-steps" aria-label="Шаги лаборатории">
      <button
        v-for="entry in steps"
        :key="entry.id"
        type="button"
        class="min-h-10 rounded px-2 py-1.5 text-center text-xs font-medium transition-colors hover:bg-muted/30 focus-visible:ring-2 focus-visible:ring-ring"
        :data-testid="`wizard-step-${entry.id}`"
        :class="step === entry.id ? 'bg-primary/15 text-primary' : 'text-muted-foreground'"
        :aria-current="step === entry.id ? 'step' : undefined"
        :disabled="preparing"
        @click="step = entry.id"
      >
        {{ entry.id }}. {{ entry.title }}
      </button>
    </nav>

    <div class="grid items-start gap-4 xl:grid-cols-2">
      <div class="flex min-w-0 flex-col gap-3">
        <Panel v-if="step === 1" title="Бумаги для обучения" data-testid="wizard-panel-1">
          <div class="space-y-3">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <span class="text-sm font-medium">Выбрано {{ lab.tickers.length }}</span>
              <Button v-if="!alpha" type="button" size="sm" variant="outline" @click="lab.tickers = [...NOTE_TORCH_5]">
                Стандартный набор NoteTorch
              </Button>
            </div>
            <TickerPicker
              v-model="lab.tickers"
              :auto-defaults="false"
              :lookback-days="Number(lab.lookbackDays) || 1500"
              :interval="10"
              label="Список обучения"
              hint="Для обучения требуется не меньше двух бумаг."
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
                      <Select v-model="screenInterval" :options="intervalOptions" placeholder="Интервал свечей" class="mt-1" :disabled="screeningPending" />
                    </label>
                    <label class="text-xs text-muted-foreground">
                      Число бумаг
                      <Input v-model.number="screenTopN" type="number" min="3" max="60" class="mt-1" :disabled="screeningPending" />
                    </label>
                    <label class="text-xs text-muted-foreground">
                      Мин. оборот, ₽
                      <Input v-model.number="screenMinVal" type="number" min="0" class="mt-1" :disabled="screeningPending" />
                    </label>
                  </div>
                </details>
                <div class="flex flex-wrap gap-2">
                  <Button type="button" size="sm" :disabled="screeningPending" data-testid="lab-moex-screen" @click="runMoexScreen">
                    <RefreshCw class="h-3.5 w-3.5" /> {{ screenBusy ? "Обновляем…" : "Подобрать на MOEX" }}
                  </Button>
                  <Button v-if="screenRows.length" type="button" size="sm" variant="outline" @click="lab.tickers = screenRows.map((row) => row.ticker)">
                    Выбрать все из таблицы
                  </Button>
                </div>
                <p v-if="screenMessage" class="text-xs text-muted-foreground" role="status">{{ screenMessage }}</p>
                <DataTable v-if="screenTable.length" class="max-h-64" :columns="screenCols" :rows="screenTable" dense data-testid="lab-screen-table">
                  <template #cell-pick="{ row, value }">
                    <input type="checkbox" :checked="value === true" :aria-label="`Выбрать ${row.ticker}`" @change="toggleScreenTicker(String(row.ticker))" />
                  </template>
                </DataTable>
              </div>
            </details>
            <div v-if="alpha" class="border-t border-border pt-3">
              <Button type="button" size="sm" variant="outline" :disabled="screeningPending || !enoughTickers" data-testid="lab-apply-pipeline" @click="applyScreenToPrefs">
                {{ savingPrefs ? "Сохраняем…" : "Сохранить выбор для терминала" }}
              </Button>
            </div>
          </div>
        </Panel>

        <Panel v-else-if="step === 2" title="Окно обучения и теста" data-testid="wizard-panel-2">
          <div class="space-y-3">
            <div class="grid grid-cols-2 gap-3">
              <label class="text-xs text-muted-foreground">
                {{ alpha ? "История, дней" : "Загрузка истории, дней" }}
                <Input v-model.number="lab.lookbackDays" type="number" min="60" class="mt-1" data-testid="lookback-days" />
              </label>
              <label class="text-xs text-muted-foreground">
                Тест, месяцев
                <Input v-model.number="lab.holdoutMonths" type="number" min="1" class="mt-1" data-testid="holdout-months" />
              </label>
            </div>
            <p v-if="windowError" class="text-xs text-destructive" role="alert">{{ windowError }}</p>
            <p v-else class="text-xs text-muted-foreground">
              {{ alpha ? "Walk-forward обучает и проверяет модель последовательно на разных участках истории." : "Для проверки годовой цели используйте 12 месяцев теста. NoteTorch обучается на доступной истории выбранных бумаг." }}
            </p>
            <details v-if="alpha" class="rounded-md border border-border px-3 py-2">
              <summary class="cursor-pointer text-xs font-medium">Параметры LightGBM</summary>
              <div class="mt-2 space-y-3">
                <label class="block max-w-48 text-xs text-muted-foreground">
                  Горизонт, баров
                  <Input v-model.number="lab.horizon" type="number" min="6" class="mt-1" data-testid="horizon-bars" />
                </label>
                <label class="flex items-center gap-2 text-sm">
                  <input v-model="lab.volScale" type="checkbox" class="rounded border-border" data-testid="vol-scale" />
                  Корректировать метки walk-forward на волатильность
                </label>
              </div>
            </details>
            <Button type="button" variant="outline" size="sm" data-testid="time-auto" @click="lab.applyAutoOptimum()">
              <RotateCcw class="h-3.5 w-3.5" /> Восстановить параметры окна
            </Button>
          </div>
        </Panel>

        <Panel v-else-if="step === 3" :title="`Обучение · ${algoName}`" data-testid="wizard-panel-3">
          <div class="space-y-3">
            <p class="break-words text-sm">{{ lab.tickers.join(", ") || "Бумаги не выбраны" }}</p>
            <p class="text-xs text-muted-foreground">
              {{ lab.holdoutMonths }} мес. теста<template v-if="alpha"> · {{ lab.lookbackDays }} дней истории · горизонт {{ lab.horizon }} баров</template>
            </p>
            <p v-if="!enoughTickers" class="text-xs text-muted-foreground">Выберите хотя бы две бумаги на первом шаге.</p>
            <p v-else-if="windowError" class="text-xs text-destructive" role="alert">{{ windowError }}</p>
            <div class="flex flex-wrap items-center gap-2">
              <Button size="sm" :disabled="busy || !canTrain" data-testid="start-train" @click="runTraining()">
                <Play class="h-3.5 w-3.5" /> {{ preparing ? "Готовим данные…" : alpha ? "Обучить и проверить" : "Обучить NoteTorch" }}
              </Button>
              <Button v-if="alpha" type="button" variant="outline" size="sm" :disabled="busy || !canTrain" data-testid="start-wf" @click="runTraining(true)">
                <LineChart class="h-3.5 w-3.5" /> Только walk-forward
              </Button>
            </div>
            <p v-if="trainError" class="text-xs text-destructive" role="alert">{{ trainError }}</p>
          </div>
        </Panel>

        <Panel v-show="step === 4 && alpha" title="Симуляция LightGBM" data-testid="wizard-panel-4">
          <LabAlphaSimulation :active="step === 4 && alpha" :tickers="lab.tickers" :lookback-days="lab.lookbackDays" />
        </Panel>
        <NoteTrainingReport v-if="!alpha" v-show="step === 4" data-testid="note-final-report" />

        <div class="flex gap-2">
          <Button type="button" variant="outline" size="sm" :disabled="step === 1 || preparing" data-testid="wizard-back" @click="back">
            <ChevronLeft class="h-3.5 w-3.5" /> Назад
          </Button>
          <Button v-if="step < 4" type="button" size="sm" :disabled="!stepOk || preparing" data-testid="wizard-next" @click="next">
            {{ step === 3 ? (alpha ? "К симуляции" : "К отчёту") : "Далее" }} <ChevronRight class="h-3.5 w-3.5" />
          </Button>
        </div>

        <JobStrip v-if="matchingJob" :job-types="jobTypes" />
        <p v-else-if="jobs.running" class="text-xs text-muted-foreground" role="status">Дождитесь завершения текущей задачи, чтобы запустить обучение.</p>
      </div>

      <div class="flex min-w-0 flex-col gap-3">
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
        <LabTrainingLog v-if="showLog || step === 3" :algo="labAlgo" :cv-rank-ics="lab.quality?.charts?.cv_rank_ics" />
      </div>
    </div>
  </div>
</template>
