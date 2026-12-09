<script setup lang="ts">
import { computed, ref, shallowRef, watch } from "vue"
import EquityChart from "@/components/charts/EquityChart.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import YearTarget from "@/components/training/YearTarget.vue"
import { api, request } from "@/lib/api"
import { num, pct, tone } from "@/lib/format"
import type { TrailingYear } from "@/lib/labQuality"
import { useJobsStore } from "@/stores/jobs"

type NoteMetrics = {
  ret?: number
  sharpe?: number
  n_days?: number
  max_dd?: number
  n_trades?: number
  conf_thresh?: number
  sticky_every?: number
  trailing_year?: TrailingYear | null
}
type NoteReport = {
  tickers?: string[]
  holdout?: NoteMetrics
  best_val?: NoteMetrics
  teacher_holdout?: NoteMetrics
  selected_checkpoint?: string
  holdout_equity_file?: string
  validation_eligible?: boolean
  evaluation_protocol?: { sharpe_target?: [number, number]; policy_holdout_evaluations?: number }
}
type Equity = { time: number[]; equity: number[] }

const props = defineProps<{ tickers: string[] }>()
const symbolKey = (values: string[]) => [...values].sort().join(",")
const activeTickers = computed(() => symbolKey(props.tickers))
const jobs = useJobsStore()
const runs = computed(() => jobs.jobs
  .filter((job) => job.type === "train_note_torch" && job.status === "completed")
  .sort((a, b) => b.created_at.localeCompare(a.created_at)))
const selected = ref("")
const preferredRun = computed(() => runs.value.find((run) => Array.isArray(run.config?.tickers)
  && symbolKey(run.config.tickers.map(String)) === activeTickers.value) ?? runs.value[0])
const runId = computed(() => runs.value.find((run) => run.id === selected.value)?.id ?? preferredRun.value?.id)
const report = shallowRef<NoteReport | null>(null)
const differentTickers = computed(() => activeTickers.value && report.value?.tickers?.length
  && symbolKey(report.value.tickers) !== activeTickers.value)
const series = shallowRef<Equity | null>(null)
const loading = ref(false)
const error = ref("")
const curveError = ref(false)
const dateFormat = new Intl.DateTimeFormat("ru-RU", {
  dateStyle: "medium", timeStyle: "short", timeZone: "Europe/Moscow",
})
const dayFormat = new Intl.DateTimeFormat("ru-RU", { dateStyle: "medium", timeZone: "Europe/Moscow" })
const period = computed(() => {
  const values = series.value?.time
  if (!values?.length) return ""
  return `${dayFormat.format(values[0]! * 1000)} — ${dayFormat.format(values.at(-1)! * 1000)}`
})
const sharpeGoal = computed(() => {
  const target = report.value?.evaluation_protocol?.sharpe_target
  const score = report.value?.holdout?.sharpe
  if (!target || score == null || !Number.isFinite(score)) return ""
  const [min, max] = target
  return `Цель Sharpe ${min}–${max} · ${score < min ? "ниже цели" : score > max ? "выше диапазона" : "в целевом диапазоне"}`
})

const checkpointLabels: Record<string, string> = {
  behavior_cloning: "Имитационное обучение",
  ppo_stage1: "Первый этап PPO",
  ppo_stage2: "Второй этап PPO",
}
const checkpoint = computed(() => {
  const name = report.value?.selected_checkpoint
  return name ? checkpointLabels[name] ?? name : ""
})

watch(runId, async (id, _, invalidate) => {
  const controller = new AbortController()
  invalidate(() => controller.abort())
  report.value = null
  series.value = null
  error.value = ""
  curveError.value = false
  loading.value = Boolean(id)
  if (!id) return
  const curve = request<Equity>(`/api/jobs/${encodeURIComponent(id)}/holdout-equity`, {
    signal: controller.signal,
  }).then((data) => {
    if (!controller.signal.aborted) series.value = data
  }).catch(() => {
    if (!controller.signal.aborted) curveError.value = true
  })
  try {
    const data = await api.jobResult(id)
    if (!controller.signal.aborted) report.value = data as NoteReport
  } catch (failure) {
    if (!controller.signal.aborted) error.value = (failure as Error).message
  } finally {
    await curve
    if (!controller.signal.aborted) loading.value = false
  }
}, { immediate: true })
</script>

<template>
  <Panel title="Отложенный тест NoteTorch">
    <template #actions>
      <select
        v-if="runs.length > 1"
        v-model="selected"
        aria-label="Прогон NoteTorch"
        class="max-w-40 rounded-md border border-border bg-background px-2 py-1 text-xs"
      >
        <option value="">Автоматический выбор</option>
        <option v-for="run in runs" :key="run.id" :value="run.id">
          {{ dateFormat.format(new Date(run.created_at)) }}
        </option>
      </select>
    </template>
    <div v-if="report?.holdout" class="space-y-3">
      <p v-if="differentTickers" class="text-xs text-muted-foreground" role="status">
        Этот прогон рассчитан для другого набора акций.
      </p>
      <p v-if="report.tickers?.length || period" class="text-xs text-muted-foreground">
        {{ [report.tickers?.join(", "), period, `${num(report.holdout.n_days, 0)} торговых дней`].filter(Boolean).join(" · ") }}
      </p>
      <div class="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="Sharpe" :value="num(report.holdout.sharpe)" :tone="tone(report.holdout.sharpe)" />
        <Stat label="Доходность" :value="pct(report.holdout.ret)" :tone="tone(report.holdout.ret)" />
        <Stat label="Макс. просадка" :value="pct(report.holdout.max_dd)" />
        <Stat label="Изменения позиций" :value="num(report.holdout.n_trades, 0)" />
      </div>
      <div v-if="series && series.equity.length > 1">
        <p class="mb-1 text-xs text-muted-foreground">Капитал после издержек · старт 1,00</p>
        <EquityChart :equity="series.equity" :times="series.time" :height="170" />
      </div>
      <p v-else-if="curveError && report.holdout_equity_file" class="text-xs text-muted-foreground" role="status">
        Кривая капитала недоступна.
      </p>
      <p v-if="report.best_val" class="text-xs text-muted-foreground">
        Выбор на валидации{{ checkpoint ? ` · ${checkpoint}` : "" }} · Sharpe {{ num(report.best_val.sharpe) }}
        · порог {{ num(report.best_val.conf_thresh) }}
        · проверка сигнала каждые {{ num(report.best_val.sticky_every, 0) }} баров
      </p>
      <p v-if="report.validation_eligible === false" class="text-xs text-muted-foreground">
        Политика не прошла фильтр валидации. Результат показан для диагностики.
      </p>
      <p v-if="report.teacher_holdout" class="text-xs text-muted-foreground">
        Базовая стратегия импульса на том же тесте · Sharpe {{ num(report.teacher_holdout.sharpe) }}
        · доходность {{ pct(report.teacher_holdout.ret) }}
      </p>
      <p v-if="sharpeGoal" class="text-xs font-medium">{{ sharpeGoal }}</p>
      <YearTarget :metrics="report.holdout.trailing_year" />
    </div>
    <p v-else-if="error" class="text-xs text-destructive" role="alert">{{ error }}</p>
    <p v-else class="text-sm text-muted-foreground">{{ loading ? "Загружаем отчёт…" : "Завершённых прогонов пока нет." }}</p>
  </Panel>
</template>
