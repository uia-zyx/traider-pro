<script setup lang="ts">
import { computed, defineAsyncComponent, onMounted, ref, watch } from "vue"
import { ChevronLeft, ChevronRight, RefreshCw } from "lucide-vue-next"
import { RouterLink, useRoute, useRouter } from "vue-router"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import Panel from "@/components/desk/Panel.vue"
import LabPortfolioRlTraining from "@/components/training/LabPortfolioRlTraining.vue"
import JobStrip from "@/components/desk/JobStrip.vue"
import DataTable from "@/components/desk/DataTable.vue"
import Select from "@/components/ui/Select.vue"
import TickerPicker from "@/components/TickerPicker.vue"
import { api } from "@/lib/api"
import {
  PORTFOLIO_RL_MAX_TICKERS,
  PORTFOLIO_RL_MOEX_TICKERS,
  portfolioJobTickers,
  portfolioTickers,
  portfolioUniverseError,
  isPortfolioRlJob,
  matchesPortfolioTickers,
} from "@/lib/portfolioRl"
import { clampStep, type WizardStep } from "@/lib/trainWizard"
import { useJobsStore } from "@/stores/jobs"
import { useLabStore } from "@/stores/lab"

const LabPortfolioRlReport = defineAsyncComponent(() => import("@/components/training/LabPortfolioRlReport.vue"))
const route = useRoute()
const router = useRouter()
const jobs = useJobsStore()
const lab = useLabStore()
const step = ref<WizardStep>(1)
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
const savedTickers = ref<string[] | null>(null)
const listSaved = computed(() => matchesPortfolioTickers(savedTickers.value, lab.tickers))
const screenError = ref("")
const importError = ref("")
const importingTickers = ref(false)
const screenMessage = ref("")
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

const universeError = computed(() => portfolioUniverseError(lab.tickers))
const stepOk = computed(() => {
  if (step.value === 1) return lab.tickers.length > 0 && !importingTickers.value
  if (step.value === 2) return !universeError.value
  return true
})
const matchingJob = computed(() => {
  const job = jobs.running ?? jobs.active
  return !!job && isPortfolioRlJob(job) && matchesPortfolioTickers(portfolioJobTickers(job), lab.tickers)
})

function goToStep(target: WizardStep) {
  step.value = target
  if (route.query.run && target !== 4) {
    const query = { ...route.query }
    delete query.run
    void router.replace({ query: { ...query, step: String(target) } })
  } else if (typeof route.query.step === "string" && route.query.step !== String(target)) {
    void router.replace({ query: { ...route.query, step: String(target) } })
  }
}

function next() {
  if (stepOk.value) goToStep(clampStep(step.value + 1))
}

function back() {
  goToStep(clampStep(step.value - 1))
}

function toggleScreenTicker(t: string) {
  const u = t.toUpperCase()
  if (lab.tickers.includes(u)) lab.tickers = lab.tickers.filter((x) => x !== u)
  else if (lab.tickers.length < PORTFOLIO_RL_MAX_TICKERS) lab.tickers = [...lab.tickers, u]
}

function chooseScreened() {
  const tickers = screenRows.value.map((row) => row.ticker)
  lab.tickers = portfolioTickers(tickers).slice(0, PORTFOLIO_RL_MAX_TICKERS)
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
    savedTickers.value = tickers
  } catch (issue) {
    tradeError.value = issue instanceof Error ? issue.message : String(issue)
  } finally {
    savingPrefs.value = false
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
    savedTickers.value = [...prefs.trade_tickers]
    step.value = 1
    screenMessage.value = lab.tickers.length ? "Загружен список бумаг из терминала." : "Список бумаг в терминале пуст."
    const query = { ...route.query }
    delete query.universe
    if (typeof query.algo === "string") query.algo = "portfolio_rl"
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
  } catch {
    /* Session storage may be unavailable. */
  }
  lab.init()
  void loadScreen()
  void importSavedTickers()
})

watch(() => route.query.universe, () => void importSavedTickers())
watch(() => route.query.algo, (algo) => {
  if (typeof algo === "string" && algo !== "portfolio_rl" && route.query.universe !== "saved") {
    void router.replace({ query: { ...route.query, algo: "portfolio_rl" } })
  }
}, { immediate: true })
watch(() => route.query.step, (stepQuery) => {
  if (typeof stepQuery === "string") step.value = clampStep(Number(stepQuery))
})
watch(step, (value) => {
  try {
    sessionStorage.setItem("traider.lab.step", String(value))
  } catch {
    /* Session storage may be unavailable. */
  }
})
</script>

<template>
  <div class="flex w-full flex-col gap-4 pb-8" data-testid="lab-wizard">
    <header>
      <h1 class="text-xl font-semibold tracking-tight">Лаборатория</h1>
      <p class="mt-1 text-sm text-muted-foreground">Выберите акции, обучите портфельную RL‑модель и проверьте её перед переходом в терминал.</p>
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
        @click="goToStep(entry.id)"
      >
        {{ entry.id }}. {{ entry.title }}
      </button>
    </nav>

    <div class="flex min-w-0 flex-col gap-3">
        <Panel v-if="step === 1" title="Акции для обучения" data-testid="wizard-panel-1">
          <div class="space-y-3">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <p class="text-sm font-medium">Выбрано {{ lab.tickers.length }}</p>
              <Button type="button" size="sm" variant="outline" :disabled="importingTickers" @click="lab.tickers = [...PORTFOLIO_RL_MOEX_TICKERS]">
                Набор MOEX · {{ PORTFOLIO_RL_MOEX_TICKERS.length }} акции
              </Button>
            </div>
            <TickerPicker
              v-model="lab.tickers"
              :auto-defaults="false"
              :max="PORTFOLIO_RL_MAX_TICKERS"
              :enable-fetch="false"
              label="Список обучения"
              hint="Выберите 15–30 разных акций MOEX."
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
                    <input type="checkbox" :checked="value === true" :disabled="value !== true && lab.tickers.length >= PORTFOLIO_RL_MAX_TICKERS" :aria-label="`Выбрать ${row.ticker}`" @change="toggleScreenTicker(String(row.ticker))" />
                  </template>
                </DataTable>
              </div>
            </details>
            <p v-if="!lab.tickers.length" class="text-xs text-muted-foreground">Выберите хотя бы одну акцию, чтобы перейти к алгоритмам.</p>
          </div>
        </Panel>


        <Panel v-else-if="step === 2" title="Алгоритм обучения" data-testid="wizard-panel-2">
          <div class="space-y-3">
            <div class="rounded-md border border-primary/50 bg-primary/10 p-3" data-testid="lab-algo">
              <h2 class="text-sm font-medium">Портфельная RL‑модель</h2>
              <p class="text-xs text-muted-foreground">Одна общая политика анализирует 15–30 выбранных акций и распределяет капитал между ними. Она может оставить часть или весь капитал в деньгах.</p>
            </div>
            <p v-if="universeError" class="text-xs text-destructive" role="alert">
              {{ universeError }} <button type="button" class="text-primary underline" @click="goToStep(1)">Выбрать акции</button>
            </p>
            <Button v-if="universeError" type="button" size="sm" variant="outline" :disabled="importingTickers" @click="lab.tickers = [...PORTFOLIO_RL_MOEX_TICKERS]">
              Набор MOEX · {{ PORTFOLIO_RL_MOEX_TICKERS.length }} акции
            </Button>
            <RouterLink :to="{ name: 'training-algorithms' }" class="block w-fit text-xs text-primary hover:underline">Расширения SDK</RouterLink>
          </div>
        </Panel>

        <Panel v-else-if="step === 3" title="Обучение · Портфельная RL‑модель" data-testid="wizard-panel-3">
          <p class="mb-3 break-words text-sm">{{ portfolioTickers(lab.tickers).join(", ") || "Акции не выбраны" }}</p>
          <LabPortfolioRlTraining :tickers="lab.tickers" @pick-tickers="goToStep(1)" />
        </Panel>
        <div v-else-if="step === 4" data-testid="wizard-panel-4">
          <LabPortfolioRlReport :tickers="lab.tickers" :preferred-run="typeof route.query.run === 'string' ? route.query.run : undefined" @train="goToStep(3)" />
        </div>
        <Panel v-else title="Торговля" data-testid="wizard-panel-5">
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
              <div class="rounded-md border border-border p-3">
                <Button type="button" size="sm" variant="outline" disabled data-testid="lab-trade-auto">Автоматическая торговля</Button>
                <p class="mt-1 text-xs text-muted-foreground">Портфельная RL‑модель пока доступна для обучения и симуляции.</p>
              </div>
            </div>
          </div>
        </Panel>


        <div class="flex gap-2">
          <Button type="button" variant="outline" size="sm" :disabled="step === 1" data-testid="wizard-back" @click="back">
            <ChevronLeft class="h-3.5 w-3.5" /> Назад
          </Button>
          <Button v-if="step < 5" type="button" size="sm" :disabled="!stepOk" data-testid="wizard-next" @click="next">
            {{ nextLabels[step - 1] }} <ChevronRight class="h-3.5 w-3.5" />
          </Button>
        </div>

        <JobStrip v-if="matchingJob" :job-types="['train_sdk']" />
        <p v-else-if="jobs.running" class="text-xs text-muted-foreground" role="status">Дождитесь завершения текущей задачи, чтобы запустить обучение.</p>
    </div>
  </div>
</template>
