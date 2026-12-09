<script setup lang="ts">
import { computed, onMounted, ref, shallowRef, watch } from "vue"
import { RouterLink } from "vue-router"
import { ArrowDownRight, ArrowRight, ArrowUpRight, CandlestickChart, Layers } from "lucide-vue-next"
import JobStrip from "@/components/desk/JobStrip.vue"
import { api, request } from "@/lib/api"
import { LAB_ALGORITHMS, labTrainingAlgorithm, type PortfolioReport } from "@/lib/portfolioRl"
import { trainingRunName, trainingRunTime } from "@/lib/trainingRuns"
import { money, num, pct, toNum } from "@/lib/format"
import { useJobsStore } from "@/stores/jobs"

const jobs = useJobsStore()
const report = shallowRef<PortfolioReport | null>(null)
const reportLoading = ref(false)
const reportError = ref(false)
const account = shallowRef<Record<string, unknown> | null>(null)
const loading = ref(true)
const latestJob = computed(() => jobs.jobs
  .filter((job) => labTrainingAlgorithm(job) && job.status === "completed")
  .sort((left, right) => (right.finished_at ?? right.created_at).localeCompare(left.finished_at ?? left.created_at))[0])
const latestRun = computed(() => latestJob.value?.id)
const latestAlgorithm = computed(() => labTrainingAlgorithm(latestJob.value) ?? "portfolio_rl")
const latestTitle = computed(() => LAB_ALGORITHMS[latestAlgorithm.value].title)

watch(latestRun, async (id, _, invalidate) => {
  const controller = new AbortController()
  invalidate(() => controller.abort())
  report.value = null
  reportLoading.value = Boolean(id)
  reportError.value = false
  if (!id) return
  try {
    const result = await request<PortfolioReport>(`/api/jobs/${encodeURIComponent(id)}/result`, { signal: controller.signal })
    if (!controller.signal.aborted) report.value = result
  } catch {
    if (!controller.signal.aborted) reportError.value = true
  } finally {
    if (!controller.signal.aborted) reportLoading.value = false
  }
}, { immediate: true })

onMounted(async () => {
  try {
    account.value = await api.liveStatus()
  } catch {
    account.value = null
  } finally {
    loading.value = false
  }
})

const accountMode = computed(() => {
  const state = account.value
  if (!state?.connected) return "Счёт не подключён"
  const mode = state.trading_mode ?? state.mode
  if (mode === "virtual" || mode === "paper") return "Виртуальный счёт"
  if (mode === "real" || mode === "bcs") return "Счёт БКС"
  return "Режим без брокера"
})
</script>

<template>
  <div class="mx-auto w-full max-w-[1320px] space-y-6 pb-8" data-testid="research-desk">
    <header class="grid gap-3 md:grid-cols-[minmax(0,1.8fr)_minmax(0,1fr)]">
      <section class="rounded-xl border border-border bg-card px-5 py-5 sm:px-7 sm:py-6">
        <h1 class="text-2xl font-semibold tracking-tight sm:text-3xl">Торговый стол</h1>
        <p class="mt-2 max-w-lg text-sm text-muted-foreground">
          Выберите акции, обучите модель и проверьте результат после издержек.
        </p>
        <div class="mt-5 flex flex-wrap gap-2.5">
          <RouterLink
            :to="{ name: 'lab', query: { step: '1' } }"
            class="inline-flex min-h-11 items-center gap-2 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary/85 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
            data-testid="home-open-lab"
          >
            Обучить модель <ArrowRight class="size-4" aria-hidden="true" />
          </RouterLink>
          <RouterLink
            to="/compare"
            class="inline-flex min-h-11 items-center rounded-lg border border-border px-4 py-2 text-sm font-medium hover:bg-muted focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
          >Сравнить стратегии</RouterLink>
        </div>
      </section>
      <section class="flex flex-col justify-between rounded-xl border border-border bg-card p-5">
        <div class="flex items-start gap-3">
          <CandlestickChart class="mt-0.5 size-5 shrink-0 text-muted-foreground" aria-hidden="true" />
          <div class="min-w-0">
            <h2 class="text-sm font-medium">Торговый счёт</h2>
            <p class="mt-1 text-xs text-muted-foreground">{{ loading && !account ? "Загрузка…" : accountMode }}</p>
            <p v-if="account?.connected" class="mt-2 text-2xl font-semibold tabular-nums">{{ money(toNum(account.equity)) }}</p>
          </div>
        </div>
        <RouterLink to="/trade" class="mt-4 inline-flex w-fit items-center gap-1.5 text-sm font-medium text-primary hover:underline">
          Открыть терминал <ArrowUpRight class="size-4" aria-hidden="true" />
        </RouterLink>
      </section>
    </header>

    <JobStrip />

    <section aria-labelledby="desk-results">
      <div class="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <h2 id="desk-results" class="text-lg font-semibold">Отложенный тест</h2>
        <div class="flex flex-wrap gap-3 text-sm text-primary">
          <RouterLink to="/models" class="hover:underline">Сохранённые модели</RouterLink>
          <RouterLink to="/sim" class="hover:underline">История симуляций</RouterLink>
        </div>
      </div>
      <article class="rounded-xl border border-border bg-card p-4">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h3 class="flex items-center gap-2 text-sm font-semibold">
            <Layers class="size-4 shrink-0 text-primary" aria-hidden="true" /> {{ latestTitle }}
          </h3>
          <RouterLink v-if="latestRun" :to="{ name: 'lab', query: { algo: latestAlgorithm, step: '4', run: latestRun } }" class="inline-flex items-center gap-1 text-sm font-medium text-primary hover:underline">
            Открыть отчёт <ArrowUpRight class="size-4" aria-hidden="true" />
          </RouterLink>
        </div>
        <p v-if="latestJob" class="mt-2 break-words text-xs text-muted-foreground" data-testid="home-training-run">
          {{ trainingRunName(latestJob, latestTitle) }}<span v-if="trainingRunTime(latestJob)"> · {{ trainingRunTime(latestJob) }}</span>
        </p>
        <p v-if="reportLoading" class="mt-3 text-sm text-muted-foreground" role="status">Загрузка…</p>
        <p v-else-if="reportError" class="mt-3 text-sm text-muted-foreground">Отчёт недоступен.</p>
        <template v-else-if="report?.holdout">
          <p v-if="report.status === 'rejected'" class="mt-2 text-xs text-muted-foreground">Стратегия отклонена по результатам проверки.</p>
          <dl class="mt-3 grid grid-cols-2 gap-3 tabular-nums sm:grid-cols-3">
            <div>
              <dt class="text-xs text-muted-foreground">Sharpe</dt>
              <dd class="mt-1 text-lg font-semibold">{{ num(report.holdout.sharpe) }}</dd>
            </div>
            <div>
              <dt class="text-xs text-muted-foreground">Доходность</dt>
              <dd class="mt-1 text-lg font-semibold">{{ pct(report.holdout.ret) }}</dd>
            </div>
            <div>
              <dt class="text-xs text-muted-foreground">Макс. просадка</dt>
              <dd class="mt-1 inline-flex items-center gap-1 text-lg font-semibold"><ArrowDownRight class="size-4" aria-hidden="true" /> {{ pct(report.holdout.max_dd) }}</dd>
            </div>
          </dl>
        </template>
        <p v-else class="mt-3 text-sm text-muted-foreground">Пока нет результата отложенного теста.</p>
      </article>
    </section>
  </div>
</template>
