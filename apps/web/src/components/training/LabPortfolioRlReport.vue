<script setup lang="ts">
import { computed, ref, shallowRef, watch } from "vue"
import { RouterLink } from "vue-router"
import EquityChart from "@/components/charts/EquityChart.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import YearTarget from "@/components/training/YearTarget.vue"
import { request } from "@/lib/api"
import { LAB_ALGORITHMS, isArchivedCrossSectionalJob, labTrainingAlgorithm, matchesPortfolioTickers, portfolioJobTickers, type LabAlgorithm, type PortfolioReport } from "@/lib/portfolioRl"
import { trainingRunName, trainingRunTime } from "@/lib/trainingRuns"
import { num, pct, tone } from "@/lib/format"
import { useJobsStore } from "@/stores/jobs"

const props = defineProps<{ tickers: string[]; algorithm: LabAlgorithm; preferredRun?: string }>()
const emit = defineEmits<{ train: [] }>()
const jobs = useJobsStore()
const report = shallowRef<PortfolioReport | null>(null)
const selected = ref("")
const loading = ref(false)
const error = ref("")
const noteSeries = shallowRef<{ time: number[]; equity: number[] } | null>(null)
const equityError = ref(false)
const preferredJob = computed(() => jobs.jobs.find((job) => job.id === props.preferredRun && job.status === "completed"
  && (labTrainingAlgorithm(job) || isArchivedCrossSectionalJob(job))))
const archived = computed(() => isArchivedCrossSectionalJob(preferredJob.value))
const model = computed(() => LAB_ALGORITHMS[labTrainingAlgorithm(preferredJob.value) ?? props.algorithm])
const note = computed(() => !archived.value && model.value.id === LAB_ALGORITHMS.note_torch.id)
const expectedTickers = computed(() => preferredJob.value ? portfolioJobTickers(preferredJob.value) : props.tickers)
const runs = computed(() => jobs.jobs.filter((job) => labTrainingAlgorithm(job) === props.algorithm && matchesPortfolioTickers(portfolioJobTickers(job), props.tickers)))
const completed = computed(() => runs.value.filter((job) => job.status === "completed").sort((left, right) => (right.finished_at ?? right.created_at).localeCompare(left.finished_at ?? left.created_at)))
const selectedJob = computed(() => props.preferredRun ? preferredJob.value : completed.value.find(({ id }) => id === selected.value) ?? completed.value[0])
const selectedId = computed(() => selectedJob.value?.id)
const runModelTitle = computed(() => archived.value ? "Кросс-секционная модель" : model.value.title)
const holdout = computed(() => report.value?.holdout)
const benchmarks = computed(() => Object.entries(report.value?.benchmarks ?? {}).filter(([, values]) => values != null))
const benchmarkLabels: Record<string, string> = {
  momentum: "Импульс",
  momentum_matched: "Импульс с теми же правилами портфеля",
  buy_hold: "Купить и держать",
  teacher_holdout: "Базовая стратегия импульса",
  cash: "Денежные средства",
}
const assetCoverage = computed(() => Object.entries(report.value?.asset_coverage ?? {}).sort(([left], [right]) => left.localeCompare(right)))
const evaluatedAssets = computed(() => assetCoverage.value.filter(([, item]) => item.evaluated_rebalances > 0).length)
const investedAssets = computed(() => assetCoverage.value.filter(([, item]) => item.invested_sessions > 0).length)
const actionLabels: Record<string, string> = {
  cash: "Деньги",
  defensive: "Защитный портфель",
  momentum: "Импульс",
  breakout: "Пробой",
  reversal: "Разворот",
  money_flow: "Денежный поток",
}
const chart = computed(() => {
  if (noteSeries.value) return noteSeries.value
  const byTime = new Map<number, number>()
  for (const point of report.value?.equity ?? []) {
    const time = Date.parse(point.date) / 1000
    if (Number.isFinite(time) && Number.isFinite(point.equity)) byTime.set(time, point.equity)
  }
  const time = [...byTime.keys()].sort((left, right) => left - right)
  return { time, equity: time.map((date) => byTime.get(date)!) }
})

watch(selectedId, async (id, _, invalidate) => {
  const controller = new AbortController()
  invalidate(() => controller.abort())
  report.value = null
  noteSeries.value = null
  equityError.value = false
  loading.value = Boolean(id)
  error.value = ""
  if (!id) return
  try {
    const result = await request<PortfolioReport>(`/api/jobs/${encodeURIComponent(id)}/result`, { signal: controller.signal })
    if (controller.signal.aborted) return
    const tickers = expectedTickers.value
    if (!Array.isArray(tickers) || !matchesPortfolioTickers(result.tickers, tickers)) {
      error.value = "Список акций в отчёте отличается от выбранного. Запустите обучение для текущего списка."
      return
    }
    report.value = note.value ? {
      ...result,
      validation: result.validation ?? result.best_val,
      benchmarks: result.teacher_holdout ? { ...result.benchmarks, teacher_holdout: result.teacher_holdout } : result.benchmarks,
    } : result
    if (note.value && result.holdout_equity_file && !result.equity?.length) {
      try {
        const series = await request<{ time: number[]; equity: number[] }>(`/api/jobs/${encodeURIComponent(id)}/holdout-equity`, { signal: controller.signal })
        if (!controller.signal.aborted) noteSeries.value = series
      } catch {
        if (!controller.signal.aborted) equityError.value = true
      }
    }
  } catch (issue) {
    if (!controller.signal.aborted) error.value = issue instanceof Error ? issue.message : String(issue)
  } finally {
    if (!controller.signal.aborted) loading.value = false
  }
}, { immediate: true })
</script>

<template>
  <Panel :title="archived ? 'Архив · кросс-секционная модель' : `${model.title} · отложенный тест`" :data-testid="note ? 'note-report' : 'portfolio-rl-report'">
    <template #actions>
      <select v-if="!preferredRun && completed.length > 1" v-model="selected" aria-label="Прогон модели" class="max-w-40 rounded-md border border-border bg-background px-2 py-1 text-xs">
        <option value="">Последний прогон</option>
        <option v-for="job in completed" :key="job.id" :value="job.id">{{ trainingRunName(job, model.title) }} · {{ trainingRunTime(job) }}</option>
      </select>
    </template>
    <p v-if="selectedJob" class="mb-3 break-words text-xs text-muted-foreground" data-testid="lab-report-run">
      <strong class="text-foreground">{{ trainingRunName(selectedJob, runModelTitle) }}</strong><span v-if="trainingRunTime(selectedJob)"> · {{ trainingRunTime(selectedJob) }}</span>
    </p>
    <p v-if="loading" class="text-sm text-muted-foreground" role="status">Загружаем отчёт…</p>
    <p v-else-if="error" class="text-sm text-destructive" role="alert">{{ error }}</p>
    <p v-else-if="preferredRun && !preferredJob" class="text-sm text-muted-foreground" role="status">Сохранённый прогон недоступен.</p>
    <div v-else-if="holdout" class="space-y-4">
      <p v-if="archived" class="text-xs text-muted-foreground">Архивная версия {{ report?.model_version ?? 1 }}</p>
      <p v-if="(preferredRun || note) && report?.tickers?.length" class="break-words text-xs text-muted-foreground">{{ report.tickers.join(", ") }}</p>
      <p v-if="report?.status === 'rejected'" class="text-sm font-medium text-destructive" role="status">Проверка отклонила стратегию. Метрики оставлены для диагностики.</p>
      <p v-else-if="note && report?.validation_eligible === false" class="text-sm font-medium text-destructive" role="status">NoteTorch не прошла проверку на валидации. Отчёт доступен для исследования.</p>
      <p v-else-if="report?.status === 'research_candidate'" class="text-sm font-medium" role="status">Кандидат для дальнейшего исследования</p>
      <ul v-if="report?.rejection_reasons?.length" class="list-inside list-disc space-y-0.5 text-xs text-muted-foreground">
        <li v-for="(reason, index) in report.rejection_reasons" :key="index">{{ reason }}</li>
      </ul>
      <p class="text-xs text-muted-foreground">{{ report?.tickers?.length }} акций · {{ holdout.start ?? '—' }} — {{ holdout.end ?? '—' }} · {{ num(holdout.n_days, 0) }} торговых дней</p>
      <div class="grid grid-cols-2 gap-2 sm:grid-cols-3">
        <Stat label="Sharpe" :value="num(holdout.sharpe)" :tone="tone(holdout.sharpe)" />
        <Stat label="Доходность" :value="pct(holdout.ret)" :tone="tone(holdout.ret)" />
        <Stat label="Макс. просадка" :value="pct(holdout.max_dd)" />
      </div>
      <p v-if="holdout.average_exposure != null || holdout.invested_sessions != null" class="text-xs text-muted-foreground">
        <span v-if="holdout.average_exposure != null">Средняя доля капитала в позициях {{ pct(holdout.average_exposure) }}</span>
        <span v-if="holdout.average_exposure != null && holdout.invested_sessions != null"> · </span>
        <span v-if="holdout.invested_sessions != null">В рынке {{ num(holdout.invested_sessions, 0) }} сессий</span>
      </p>
      <div v-if="chart.time.length > 1">
        <p class="mb-1 text-xs text-muted-foreground">Капитал на отложенных данных</p>
        <EquityChart :equity="chart.equity" :times="chart.time" :height="215" />
      </div>
      <p v-else-if="equityError" class="text-xs text-muted-foreground" role="status">Кривая капитала недоступна.</p>
      <p v-if="report?.protocol?.sharpe_target && report.protocol.sharpe_target_met != null" class="text-xs text-muted-foreground">
        Цель Sharpe {{ report.protocol.sharpe_target.join("–") }} · {{ report.protocol.sharpe_target_met ? "нижняя граница достигнута на тесте" : "ниже цели на тесте" }}
      </p>
      <p v-else-if="note && report?.evaluation_protocol?.sharpe_target" class="text-xs text-muted-foreground">
        Цель Sharpe {{ report.evaluation_protocol.sharpe_target.join("–") }}
      </p>
      <details v-if="assetCoverage.length" class="rounded-md border border-border px-3 py-2">
        <summary class="cursor-pointer text-sm font-medium">Акции в портфеле</summary>
        <p class="mt-2 text-xs text-muted-foreground">
          Рассмотрено {{ evaluatedAssets }} из {{ report?.tickers?.length ?? assetCoverage.length }} выбранных акций · открыты позиции по {{ investedAssets }}.
          Для отдельных акций допустим нулевой вес.
        </p>
        <div class="mt-2 max-h-72 overflow-auto">
          <table class="min-w-[30rem] text-left text-xs" data-testid="portfolio-rl-assets">
            <caption class="sr-only">Участие каждой акции в отложенном тесте</caption>
            <thead class="sticky top-0 bg-background text-muted-foreground"><tr><th scope="col">Акция</th><th scope="col">Пересмотров</th><th scope="col">Сессий в позиции</th><th scope="col">Средний вес</th><th scope="col">Макс. вес</th></tr></thead>
            <tbody>
              <tr v-for="[ticker, values] in assetCoverage" :key="ticker" class="border-t border-border">
                <th scope="row" class="py-1 font-normal">{{ ticker }}</th><td>{{ num(values.evaluated_rebalances, 0) }}</td><td>{{ num(values.invested_sessions, 0) }}</td><td>{{ pct(values.mean_weight) }}</td><td>{{ pct(values.max_weight) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p v-if="holdout.action_counts" class="mt-2 text-xs text-muted-foreground">Решения политики · {{ Object.entries(holdout.action_counts).map(([name, count]) => `${actionLabels[name] ?? name} ${count}`).join(" · ") }}</p>
      </details>
      <YearTarget :metrics="holdout.trailing_year" />
      <RouterLink
        v-if="!archived && selectedId" :to="{ name: 'trade', query: { mode: 'manual', model: `job:${selectedId}` } }"
        class="inline-block text-sm text-primary hover:underline" data-testid="lab-report-terminal"
      >Выбрать в терминале · ручной режим</RouterLink>
      <details v-if="report?.validation || report?.stress_test || benchmarks.length" class="rounded-md border border-border px-3 py-2">
        <summary class="cursor-pointer text-sm font-medium">Валидация и сравнение</summary>
        <div class="mt-2 space-y-3">
          <p v-if="report?.validation" class="text-xs text-muted-foreground">
            Валидация · Sharpe {{ num(report.validation.sharpe) }} · доходность {{ pct(report.validation.ret) }} · просадка {{ pct(report.validation.max_dd) }}
          </p>
          <div v-if="report?.validation?.folds?.length" class="overflow-x-auto">
            <table class="min-w-[30rem] text-left text-xs">
              <caption class="mb-1 text-left font-medium">Тестовые окна валидации</caption>
              <thead class="text-muted-foreground">
                <tr><th scope="col">Период</th><th scope="col">Sharpe</th><th scope="col">Доходность</th><th scope="col">Просадка</th><th scope="col">Сверх ориентира</th></tr>
              </thead>
              <tbody>
                <tr v-for="(fold, index) in report.validation.folds" :key="index" class="border-t border-border">
                  <th scope="row" class="py-1 font-normal">{{ fold.start ?? '—' }} — {{ fold.end ?? '—' }}</th>
                  <td>{{ num(fold.sharpe) }}</td><td>{{ pct(fold.ret) }}</td><td>{{ pct(fold.max_dd) }}</td><td>{{ pct(fold.excess_ret) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p v-if="report?.stress_test" class="text-xs text-muted-foreground">
            Стресс-тест с удвоенными издержками · Sharpe {{ num(report.stress_test.sharpe) }} · доходность {{ pct(report.stress_test.ret) }} · просадка {{ pct(report.stress_test.max_dd) }}
          </p>
          <table v-if="benchmarks.length" class="w-full text-left text-xs">
            <caption class="sr-only">Ориентиры на отложенном периоде</caption>
            <thead class="text-muted-foreground"><tr><th scope="col">Стратегия</th><th scope="col">Sharpe</th><th scope="col">Доходность</th></tr></thead>
            <tbody>
              <tr v-for="[id, values] in benchmarks" :key="id" class="border-t border-border">
                <th scope="row" class="py-1 font-normal">{{ benchmarkLabels[id] ?? id }}</th>
                <td>{{ num(values?.sharpe) }}</td><td>{{ pct(values?.ret) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </details>
    </div>
    <p v-else-if="report?.status === 'rejected'" class="text-sm text-destructive" role="status">Проверка отклонила стратегию. Для этого прогона нет результата отложенного теста.</p>
    <p v-else-if="report" class="text-sm text-muted-foreground">Для этого прогона результат отложенного теста недоступен.</p>
    <p v-else-if="runs.some((job) => job.status === 'running' || job.status === 'queued')" class="text-sm text-muted-foreground" role="status">Отчёт появится по завершении обучения.</p>
    <div v-else class="space-y-2">
      <p class="text-sm text-muted-foreground">Для выбранных акций пока нет завершённого прогона.</p>
      <button type="button" class="text-sm text-primary underline" @click="emit('train')">Перейти к обучению</button>
    </div>
  </Panel>
</template>
