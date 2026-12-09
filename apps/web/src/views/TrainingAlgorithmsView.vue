<script setup lang="ts">
import { computed, onMounted, ref, shallowRef, watch } from "vue"
import { RouterLink, useRoute } from "vue-router"
import { ArrowRight, Play, RefreshCw } from "lucide-vue-next"
import JobStrip from "@/components/desk/JobStrip.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import Badge from "@/components/ui/Badge.vue"
import Button from "@/components/ui/Button.vue"
import { request, type Job } from "@/lib/api"
import { ARCHIVED_CROSS_SECTIONAL_ALGORITHM, LAB_ALGORITHMS, labTrainingAlgorithm, NOTE_TORCH_ALGORITHM, PORTFOLIO_RL_ALGORITHM } from "@/lib/portfolioRl"
import { TRAINING_RUN_NAME_LIMIT, trainingRunName, trainingRunNameError, trainingRunTime } from "@/lib/trainingRuns"
import Input from "@/components/ui/Input.vue"
import { num, pct, tone } from "@/lib/format"
import { jobStatusLabel } from "@/lib/jobPresentation"
import { useJobsStore } from "@/stores/jobs"

type Algorithm = { id: string; title: string; builtin: boolean }
const archivedAlgorithms = new Set([ARCHIVED_CROSS_SECTIONAL_ALGORITHM, "train_alpha", "train_alpha_rank", "nested_wf_rank", "train_rl", "train_rl_sweep"])
const jobs = useJobsStore()
const route = useRoute()
const algorithms = shallowRef<Algorithm[]>([])
const activeAlgorithmId = ref("")
const config = ref("{}")
const runName = ref("")
const nameError = computed(() => trainingRunNameError(runName.value))
const activeRunId = ref("")
const loading = ref(true)
const submitting = ref(false)
const resultLoading = ref(false)
const catalogError = ref("")
const submitError = ref("")
const resultError = ref("")
const report = shallowRef<Record<string, unknown> | null>(null)
const sdkJobTypes = ["train_sdk"] as const
const builtinCards = computed(() => Object.entries(LAB_ALGORITHMS).filter(([, entry]) => algorithms.value.some((algorithm) => algorithm.id === entry.id)))
const plugins = computed(() => algorithms.value.filter((algorithm) => !algorithm.builtin && algorithm.id !== PORTFOLIO_RL_ALGORITHM && algorithm.id !== NOTE_TORCH_ALGORITHM && !archivedAlgorithms.has(algorithm.id)))
const activeAlgorithm = computed(() => plugins.value.find((plugin) => plugin.id === activeAlgorithmId.value))
const runs = computed(() => jobs.jobs.filter((job) => job.type === "train_sdk"))
const activeRun = computed(() => runs.value.find((job) => job.id === activeRunId.value) ?? runs.value[0])

watch(() => route.query.run, (id) => {
  activeRunId.value = typeof id === "string" ? id : ""
}, { immediate: true })

function runTitle(job: Job) {
  const id = job.config?.algorithm_id
  if (id === ARCHIVED_CROSS_SECTIONAL_ALGORITHM) return "Кросс-секционная модель · архив"
  if (typeof id !== "string") return "Алгоритм SDK"
  return algorithms.value.find((algorithm) => algorithm.id === id)?.title ?? id
}

function metric(name: string) {
  const value = report.value?.[name]
  return typeof value === "number" && Number.isFinite(value) ? value : null
}

const headlineMetrics = computed(() => [
  { name: "Sharpe", value: metric("sharpe"), percent: false },
  { name: "Доходность", value: metric("ret"), percent: true },
  { name: "Макс. просадка", value: metric("max_dd"), percent: true },
].filter(({ value }) => value != null))

async function loadCatalog() {
  loading.value = true
  catalogError.value = ""
  try {
    const response = await request<{ algorithms: Algorithm[] }>("/api/training/algorithms")
    algorithms.value = response.algorithms
    if (!activeAlgorithm.value) activeAlgorithmId.value = plugins.value[0]?.id ?? ""
  } catch (issue) {
    catalogError.value = issue instanceof Error ? issue.message : String(issue)
  } finally {
    loading.value = false
  }
}

function selectAlgorithm(id: string) {
  if (activeAlgorithmId.value === id) return
  activeAlgorithmId.value = id
  config.value = "{}"
  submitError.value = ""
}

async function start() {
  if (!activeAlgorithm.value || submitting.value || jobs.running || nameError.value) return
  submitError.value = ""
  let parameters: unknown
  try {
    parameters = JSON.parse(config.value)
  } catch {
    submitError.value = "Проверьте синтаксис JSON."
    return
  }
  if (parameters === null || typeof parameters !== "object" || Array.isArray(parameters)) {
    submitError.value = "Укажите параметры как объект JSON, например {}."
    return
  }
  submitting.value = true
  try {
    const name = runName.value.trim()
    const job = await jobs.start("train_sdk", { algorithm_id: activeAlgorithm.value.id, parameters, ...(name ? { name } : {}) })
    activeRunId.value = job.id
  } catch (issue) {
    submitError.value = issue instanceof Error ? issue.message : String(issue)
  } finally {
    submitting.value = false
  }
}

watch([() => activeRun.value?.id, () => activeRun.value?.status], async ([id, status], _, invalidate) => {
  const controller = new AbortController()
  invalidate(() => controller.abort())
  report.value = null
  resultError.value = ""
  resultLoading.value = Boolean(id && status === "completed")
  if (!id || status !== "completed") return
  try {
    const data = await request<Record<string, unknown>>(`/api/jobs/${encodeURIComponent(id)}/result`, { signal: controller.signal })
    if (!controller.signal.aborted) report.value = data
  } catch (issue) {
    if (!controller.signal.aborted) resultError.value = issue instanceof Error ? issue.message : String(issue)
  } finally {
    if (!controller.signal.aborted) resultLoading.value = false
  }
}, { immediate: true })

onMounted(loadCatalog)
</script>

<template>
  <div class="flex flex-col gap-4 pb-8" data-testid="training-algorithms">
    <header class="flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 class="text-xl font-semibold tracking-tight">Алгоритмы обучения</h1>
        <p class="mt-1 text-sm text-muted-foreground">Выберите встроенный режим или запустите установленный алгоритм SDK.</p>
      </div>
      <Button type="button" size="sm" variant="outline" :disabled="loading" @click="loadCatalog">
        <RefreshCw class="h-4 w-4" /> Обновить список
      </Button>
    </header>
    <p v-if="catalogError" class="text-sm text-destructive" role="alert">{{ catalogError }}</p>
    <p v-if="loading && !algorithms.length" class="text-sm text-muted-foreground" role="status">Загружаем алгоритмы…</p>
    <Panel v-if="builtinCards.length" title="Встроенные алгоритмы">
      <div class="grid gap-3 sm:grid-cols-2">
        <section v-for="[slug, model] in builtinCards" :key="slug" class="rounded-md border border-border p-3">
          <h2 class="text-sm font-semibold">{{ model.title }}</h2>
          <p class="mt-1 text-xs text-muted-foreground">{{ model.description }}</p>
          <RouterLink :to="{ name: 'lab', query: { algo: slug, step: '1' } }" :aria-label="`Открыть в лаборатории · ${model.title}`" class="mt-2 inline-flex items-center gap-1 text-sm font-medium text-primary hover:underline">
            Открыть в лаборатории <ArrowRight class="h-3.5 w-3.5" />
          </RouterLink>
        </section>
      </div>
    </Panel>
    <div v-if="!loading || plugins.length || runs.length" class="grid items-start gap-4 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
      <div class="flex min-w-0 flex-col gap-3">
        <Panel title="Установленные алгоритмы SDK">
          <form v-if="plugins.length" class="space-y-3" @submit.prevent="start">
            <label class="block text-xs text-muted-foreground">
              Алгоритм
              <select
                :value="activeAlgorithmId" data-testid="sdk-algorithm"
                class="mt-1 block w-full rounded-md border border-border bg-background px-2 py-2 text-sm text-foreground"
                :disabled="submitting" @change="selectAlgorithm(($event.target as HTMLSelectElement).value)"
              >
                <option v-for="plugin in plugins" :key="plugin.id" :value="plugin.id">{{ plugin.title }}</option>
              </select>
            </label>
            <p v-if="activeAlgorithm" class="break-all font-mono text-xs text-muted-foreground">{{ activeAlgorithm.id }}</p>
            <label class="block text-xs text-muted-foreground">
              Имя прогона (необязательно, до {{ TRAINING_RUN_NAME_LIMIT }} символов)
              <Input v-model="runName" class="mt-1" data-testid="sdk-run-name" :disabled="submitting" />
            </label>
            <p v-if="nameError" class="text-xs text-destructive" role="alert">{{ nameError }}</p>
            <label class="block text-xs text-muted-foreground">
              Параметры алгоритма, JSON
              <textarea
                v-model="config" rows="6" data-testid="sdk-parameters" :disabled="submitting"
                class="mt-1 block w-full resize-y rounded-md border border-border bg-background p-2 font-mono text-sm text-foreground"
                spellcheck="false"
              />
            </label>
            <p v-if="submitError" class="text-xs text-destructive" role="alert">{{ submitError }}</p>
            <p v-if="jobs.running" class="text-xs text-muted-foreground">Запуск доступен после завершения текущей задачи.</p>
            <Button type="submit" size="sm" data-testid="sdk-start" :disabled="submitting || Boolean(jobs.running) || !activeAlgorithm || !!nameError">
              <Play class="h-4 w-4" /> {{ submitting ? "Запускаем…" : "Запустить" }}
            </Button>
          </form>
          <p v-else-if="!catalogError" class="text-sm text-muted-foreground">На сервере пока нет установленных алгоритмов SDK.</p>
        </Panel>
        <JobStrip :job-types="sdkJobTypes" />
      </div>
      <Panel title="Прогоны SDK">
        <div v-if="runs.length" class="space-y-3">
          <ul class="max-h-56 divide-y divide-border overflow-auto">
            <li v-for="job in runs" :key="job.id">
              <button
                type="button" :aria-pressed="activeRun?.id === job.id" :data-testid="`sdk-run-${job.id}`"
                class="flex w-full items-center justify-between gap-2 rounded px-2 py-2 text-left hover:bg-muted/40"
                :class="activeRun?.id === job.id ? 'bg-primary/10' : ''" @click="activeRunId = job.id"
              >
                <span class="min-w-0 break-words">
                  <span class="block text-sm font-medium">{{ trainingRunName(job, runTitle(job)) }}</span>
                  <span class="block text-xs text-muted-foreground">{{ trainingRunTime(job) }}</span>
                </span>
                <Badge :variant="job.status === 'failed' ? 'destructive' : 'outline'">{{ jobStatusLabel[job.status] }}</Badge>
              </button>
            </li>
          </ul>
          <p v-if="activeRun?.error || resultError" class="text-xs text-destructive" role="alert">{{ activeRun?.error || resultError }}</p>
          <RouterLink v-if="activeRun?.status === 'completed' && (labTrainingAlgorithm(activeRun) || activeRun.config?.algorithm_id === ARCHIVED_CROSS_SECTIONAL_ALGORITHM)" :to="{ name: 'lab', query: { algo: labTrainingAlgorithm(activeRun), step: '4', run: activeRun.id } }" class="text-sm text-primary hover:underline">
            {{ activeRun.config?.algorithm_id === ARCHIVED_CROSS_SECTIONAL_ALGORITHM ? "Открыть архивный отчёт" : "Открыть отчёт в лаборатории" }}
          </RouterLink>
          <p v-if="resultLoading" class="text-xs text-muted-foreground" role="status">Загружаем результат…</p>
          <div v-if="report" class="space-y-3" data-testid="sdk-result">
            <div v-if="headlineMetrics.length" class="grid grid-cols-2 gap-2 sm:grid-cols-3">
              <Stat v-for="value in headlineMetrics" :key="value.name" :label="value.name" :value="value.percent ? pct(value.value) : num(value.value)" :tone="tone(value.value)" />
            </div>
            <details class="rounded-md border border-border px-3 py-2" :open="!headlineMetrics.length">
              <summary class="cursor-pointer text-sm font-medium">Результат алгоритма</summary>
              <pre class="mt-2 max-h-64 overflow-auto text-xs">{{ JSON.stringify(report, null, 2) }}</pre>
            </details>
          </div>
        </div>
        <p v-else class="text-sm text-muted-foreground">Прогоны появятся после запуска алгоритма SDK.</p>
      </Panel>
    </div>
  </div>
</template>
