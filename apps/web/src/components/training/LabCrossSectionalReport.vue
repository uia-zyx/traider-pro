<script setup lang="ts">
import { computed, ref, shallowRef, watch } from "vue"
import EquityChart from "@/components/charts/EquityChart.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import YearTarget from "@/components/training/YearTarget.vue"
import { request } from "@/lib/api"
import { crossSectionalJobTickers, isCrossSectionalJob, matchesCrossSectionalTickers, type CrossSectionalReport } from "@/lib/crossSectional"
import { num, pct, tone } from "@/lib/format"
import { useJobsStore } from "@/stores/jobs"

const props = defineProps<{ tickers: string[] }>()
const emit = defineEmits<{ train: [] }>()
const jobs = useJobsStore()
const report = shallowRef<CrossSectionalReport | null>(null)
const selected = ref("")
const loading = ref(false)
const error = ref("")
const formatTime = new Intl.DateTimeFormat("ru-RU", { dateStyle: "short", timeStyle: "short", timeZone: "Europe/Moscow" })
const runs = computed(() => jobs.jobs.filter((job) => isCrossSectionalJob(job) && matchesCrossSectionalTickers(crossSectionalJobTickers(job), props.tickers)))
const completed = computed(() => runs.value.filter((job) => job.status === "completed").sort((left, right) => right.created_at.localeCompare(left.created_at)))
const selectedId = computed(() => completed.value.find(({ id }) => id === selected.value)?.id ?? completed.value[0]?.id)
const holdout = computed(() => report.value?.holdout)
const benchmarks = computed(() => Object.entries(report.value?.benchmarks ?? {}).filter(([, values]) => values != null))
const benchmarkLabels: Record<string, string> = {
  momentum: "Импульс",
  momentum_matched: "Импульс с теми же правилами портфеля",
  buy_hold: "Купить и держать",
  cash: "Денежные средства",
}
const chart = computed(() => {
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
  loading.value = Boolean(id)
  error.value = ""
  if (!id) return
  try {
    const result = await request<CrossSectionalReport>(`/api/jobs/${encodeURIComponent(id)}/result`, { signal: controller.signal })
    if (controller.signal.aborted) return
    if (!matchesCrossSectionalTickers(result.tickers, props.tickers)) {
      error.value = "Список акций в отчёте отличается от выбранного. Запустите обучение для текущего списка."
      return
    }
    report.value = result
  } catch (issue) {
    if (!controller.signal.aborted) error.value = issue instanceof Error ? issue.message : String(issue)
  } finally {
    if (!controller.signal.aborted) loading.value = false
  }
}, { immediate: true })
</script>

<template>
  <Panel title="Кросс-секционная модель · отложенный тест" data-testid="cross-sectional-report">
    <template #actions>
      <select v-if="completed.length > 1" v-model="selected" aria-label="Прогон модели" class="max-w-40 rounded-md border border-border bg-background px-2 py-1 text-xs">
        <option value="">Последний прогон</option>
        <option v-for="job in completed" :key="job.id" :value="job.id">{{ formatTime.format(new Date(job.created_at)) }}</option>
      </select>
    </template>
    <p v-if="loading" class="text-sm text-muted-foreground" role="status">Загружаем отчёт…</p>
    <p v-else-if="error" class="text-sm text-destructive" role="alert">{{ error }}</p>
    <div v-else-if="holdout" class="space-y-4">
      <p v-if="report?.status === 'rejected'" class="text-sm font-medium text-destructive" role="status">Проверка отклонила стратегию. Метрики оставлены для диагностики.</p>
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
      <div v-if="chart.time.length > 1">
        <p class="mb-1 text-xs text-muted-foreground">Капитал на отложенных данных</p>
        <EquityChart :equity="chart.equity" :times="chart.time" :height="215" />
      </div>
      <p v-if="report?.protocol?.sharpe_target && report.protocol.sharpe_target_met != null" class="text-xs text-muted-foreground">
        Цель Sharpe {{ report.protocol.sharpe_target.join("–") }} · {{ report.protocol.sharpe_target_met ? "нижняя граница достигнута на тесте" : "ниже цели на тесте" }}
      </p>
      <YearTarget :metrics="holdout.trailing_year" />
      <details v-if="report?.validation || report?.stress_test || benchmarks.length" class="rounded-md border border-border px-3 py-2">
        <summary class="cursor-pointer text-sm font-medium">Валидация и сравнение</summary>
        <div class="mt-2 space-y-3">
          <p v-if="report?.validation" class="text-xs text-muted-foreground">
            Валидация · Sharpe {{ num(report.validation.sharpe) }} · доходность {{ pct(report.validation.ret) }} · просадка {{ pct(report.validation.max_dd) }}
          </p>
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
