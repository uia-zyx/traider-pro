<script setup lang="ts">
import { computed, ref, shallowRef, watch } from "vue"
import { RouterLink } from "vue-router"
import JobStrip from "@/components/desk/JobStrip.vue"
import Panel from "@/components/desk/Panel.vue"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import { api } from "@/lib/api"
import { num, pct } from "@/lib/format"
import { useJobsStore } from "@/stores/jobs"

type Metrics = { sharpe: number; ret: number; max_dd: number; n_days: number }
type Comparison = {
  symbols: string[]
  archive_from: string
  archive_to: string
  protocol: { cost_bps_per_side: number; stress_cost_bps_per_side: number }
  folds: { test_start: string; test_end: string; selected: string }[]
  oos: Record<string, Metrics>
  oos_stress: Record<string, Metrics>
  all_pairwise_sharpe_delta_intervals_positive: boolean
}

const names: Record<string, string> = {
  selected: "Выбор на валидации",
  cash: "Деньги",
  equal_weight: "Равные веса",
  relative_strength: "Относительная сила",
  trend_top_1: "Тренд · одна акция",
  trend_top_2: "Тренд · две акции",
  ridge: "Ridge",
  ridge_cost_gate: "Ridge с издержками",
  hist_gradient: "Градиентный бустинг",
}
const jobs = useJobsStore()
const tickers = ref("SBER, LKOH, GAZP")
const firstTest = ref("2025-01-01")
const moscowDay = new Intl.DateTimeFormat("sv-SE", { timeZone: "Europe/Moscow" }).format(new Date())
const previous = new Date(`${moscowDay}T00:00:00Z`)
previous.setUTCDate(previous.getUTCDate() - 1)
const yesterday = previous.toISOString().slice(0, 10)
const asOf = ref(yesterday)
const pending = ref(false)
const inputError = ref("")
const historyLoading = ref(false)
const historyError = ref("")
const report = shallowRef<Comparison | null>(null)

const latest = computed(() => jobs.jobs
  .filter((job) => job.type === "policy_benchmark" && job.status === "completed")
  .sort((a, b) => b.created_at.localeCompare(a.created_at))[0])
const latestId = computed(() => latest.value?.id)
const rows = computed(() => Object.entries(report.value?.oos ?? {})
  .sort(([a], [b]) => Number(b === "selected") - Number(a === "selected")))

watch(latestId, async (id, _, invalidate) => {
  if (!id) return
  let cancelled = false
  invalidate(() => { cancelled = true })
  historyLoading.value = true
  historyError.value = ""
  try {
    const data = await api.jobResult(id)
    if (!cancelled) report.value = data as unknown as Comparison
  } catch (error) {
    if (!cancelled) historyError.value = (error as Error).message
  } finally {
    if (!cancelled) historyLoading.value = false
  }
}, { immediate: true })

async function start() {
  inputError.value = ""
  const list = [...new Set(tickers.value.toUpperCase().split(/[\s,]+/).filter(Boolean))]
  if (list.length < 2 || list.some((item) => !/^[A-Z0-9]{1,24}$/.test(item))) {
    inputError.value = "Укажите не менее двух тикеров MOEX"
    return
  }
  pending.value = true
  try {
    await jobs.start("policy_benchmark", { tickers: list, first_test: firstTest.value, as_of: asOf.value })
  } catch {
    // The shared job strip shows the API failure.
  } finally {
    pending.value = false
  }
}
</script>

<template>
  <div class="mx-auto w-full max-w-[1320px] space-y-4 pb-8">
    <header>
      <h1 class="text-xl font-semibold tracking-tight">Сравнение стратегий</h1>
      <p class="mt-1 text-sm text-muted-foreground">
        Сравните обучаемые и базовые стратегии на одинаковых датах и с одинаковыми издержками.
      </p>
    </header>
    <JobStrip />
    <Panel title="Новый прогон">
      <form class="grid gap-3 lg:grid-cols-[2fr_1fr_1fr_auto]" @submit.prevent="start">
        <label class="space-y-1.5 text-sm">
          <span class="text-muted-foreground">Тикеры MOEX через запятую</span>
          <Input v-model="tickers" required />
        </label>
        <label class="space-y-1.5 text-sm">
          <span class="text-muted-foreground">Начало тестирования</span>
          <Input v-model="firstTest" type="date" :max="asOf" required />
        </label>
        <label class="space-y-1.5 text-sm">
          <span class="text-muted-foreground">Последний день</span>
          <Input v-model="asOf" type="date" :min="firstTest" :max="yesterday" required />
        </label>
        <Button type="submit" class="self-end" :disabled="pending || !!jobs.running">Запустить</Button>
      </form>
      <p v-if="inputError" class="mt-2 text-xs text-destructive" role="alert">{{ inputError }}</p>
      <p class="mt-3 text-xs text-muted-foreground">
        Для прогона нужна локальная 10-минутная история и примерно год данных перед первым тестом.
        <RouterLink class="text-primary hover:underline" to="/data">Свечи MOEX</RouterLink>
      </p>
    </Panel>
    <p v-if="historyLoading" class="text-sm text-muted-foreground" role="status">Загружаем результат…</p>
    <p v-if="historyError" class="text-sm text-destructive" role="alert">{{ historyError }}</p>
    <Panel v-if="report" title="Последний завершённый прогон">
      <p class="mb-3 text-xs text-muted-foreground">
        {{ report.symbols.join(", ") }} · {{ report.folds[0]?.test_start }} — {{ report.folds.at(-1)?.test_end }}
        · {{ report.folds.length }} отложенных окон · {{ report.protocol.cost_bps_per_side }} б.п. за сторону
      </p>
      <div class="overflow-x-auto">
        <table class="w-full text-left text-sm">
          <thead class="text-xs text-muted-foreground">
            <tr>
              <th scope="col" class="px-2 py-2">Стратегия</th>
              <th scope="col" class="px-2 py-2">Sharpe</th>
              <th scope="col" class="px-2 py-2">Доходность</th>
              <th scope="col" class="px-2 py-2">Просадка</th>
              <th scope="col" class="px-2 py-2">Sharpe при {{ report.protocol.stress_cost_bps_per_side }} б.п.</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="[key, row] in rows" :key="key" class="border-t border-border tabular-nums">
              <th scope="row" class="px-2 py-2 font-medium">{{ names[key] ?? key }}</th>
              <td class="px-2 py-2">{{ num(row.sharpe) }}</td>
              <td class="px-2 py-2">{{ pct(row.ret) }}</td>
              <td class="px-2 py-2">{{ pct(row.max_dd) }}</td>
              <td class="px-2 py-2">{{ num(report.oos_stress[key]?.sharpe) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <details class="mt-3 text-xs text-muted-foreground">
        <summary class="cursor-pointer">Стратегии по тестовым окнам</summary>
        <ul class="mt-2 space-y-1">
          <li v-for="fold in report.folds" :key="fold.test_start">
            {{ fold.test_start }} — {{ fold.test_end }} · {{ names[fold.selected] ?? fold.selected }}
          </li>
        </ul>
      </details>
      <p class="mt-3 text-xs text-muted-foreground">
        {{ report.all_pairwise_sharpe_delta_intervals_positive
          ? "Выбранная стратегия опередила все базовые по нижней границе 95%-го интервала разницы Sharpe."
          : "Статистическое преимущество над всеми базовыми стратегиями не подтверждено." }}
      </p>
    </Panel>
  </div>
</template>
