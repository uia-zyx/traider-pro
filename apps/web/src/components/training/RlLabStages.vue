<script setup lang="ts">
import { computed, onMounted, ref, watch } from "vue"
import { RouterLink } from "vue-router"
import { RefreshCw } from "lucide-vue-next"
import EquityChart from "@/components/charts/EquityChart.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import YearTarget from "@/components/training/YearTarget.vue"
import RlLeaderboard from "@/components/training/RlLeaderboard.vue"
import RlTrainingForm from "@/components/training/RlTrainingForm.vue"
import Button from "@/components/ui/Button.vue"
import { fmtDate, money, num, pct, periodHint, tone } from "@/lib/format"
import { useRlStore } from "@/stores/rl"
import { useJobsStore } from "@/stores/jobs"

const props = defineProps<{ mode: "train" | "simulation"; tickers: string[] }>()
const rl = useRlStore()
const jobs = useJobsStore()
const backtestId = ref("")
const backtestError = ref("")
const backtest = computed(() => jobs.jobs.find((job) => job.id === backtestId.value) ?? null)
const backtestResult = computed(() => jobs.activeId === backtestId.value && backtest.value?.status === "completed" ? jobs.lastResult : null)
const runId = computed(() => {
  const output = backtestResult.value?.out_dir
  return typeof output === "string" ? output.split(/[\\/]/).filter(Boolean).at(-1) : undefined
})

async function runBacktest() {
  const policy = rl.selectedRow?.policy
  if (!policy || jobs.running) return
  backtestError.value = ""
  try {
    const job = await jobs.start("backtest_rl", { model: policy })
    backtestId.value = job.id
  } catch (error) {
    backtestError.value = (error as Error).message
  }
}
const loading = ref(true)
const costs = computed(() => rl.leaderboard?.execution)
const reportTickers = computed(() => rl.leaderboard?.tickers ?? rl.leaderboard?.coverage?.map(({ ticker }) => ticker) ?? [])
const differentTickers = computed(() => props.tickers.length > 0 && reportTickers.value.length > 0
  && [...reportTickers.value].sort().join(",") !== [...props.tickers].sort().join(","))
const targetStatus = computed(() => {
  const sharpe = rl.portfolio?.sharpe
  if (sharpe == null || !Number.isFinite(sharpe) || !rl.portfolio?.ok || rl.leaderboard?.selection !== "validation_only") {
    return "Недостаточно данных"
  }
  if (sharpe < 5) return "Ниже цели"
  return sharpe > 10 ? "Выше диапазона" : "В целевом диапазоне"
})

onMounted(async () => {
  try {
    await rl.init()
    rl.settings.tickers = [...props.tickers]
  } finally {
    loading.value = false
  }
})
watch(() => props.tickers, (tickers) => {
  if (!loading.value) rl.settings.tickers = [...tickers]
}, { deep: true })
</script>

<template>
  <div class="min-w-0 space-y-4" data-testid="rl-workspace">
    <RlTrainingForm v-if="mode === 'train'" :loading="loading" :tickers="tickers" />

    <template v-else>
      <p v-if="differentTickers" class="text-xs text-muted-foreground" role="status">
        Последний отчёт RL рассчитан для {{ reportTickers.join(", ") }}. Чтобы проверить текущий набор акций, запустите обучение.
      </p>
      <Panel title="Портфель на отложенном тесте">
        <div v-if="rl.portfolio?.ok" class="space-y-4">
          <div class="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <Stat label="Sharpe" :value="num(rl.portfolio.sharpe)" :tone="tone(rl.portfolio.sharpe)" hint="Годовой по дневным доходностям" />
            <Stat label="Доходность" :value="pct(rl.portfolio.ret)" :tone="tone(rl.portfolio.ret)" />
            <Stat label="Макс. просадка" :value="pct(rl.portfolio.max_dd)" />
            <Stat label="Купить и держать" :value="pct(rl.portfolio.buy_hold_avg_ret)" hint="Без издержек" />
          </div>
          <p v-if="rl.portfolio.tickers?.length" class="text-xs text-muted-foreground">
            {{ rl.portfolio.tickers.join(", ") }} · {{ periodHint({ times: rl.portfolioEquity.time, nDays: rl.portfolio.n_days }) }}
          </p>
          <EquityChart v-if="rl.portfolioEquity.equity.length > 1" :equity="rl.portfolioEquity.equity" :times="rl.portfolioEquity.time" :height="184" />
          <p v-if="rl.portfolioError" class="text-xs text-destructive" role="alert">Кривая капитала недоступна · {{ rl.portfolioError }}</p>
        </div>
        <p v-else class="text-sm text-muted-foreground">
          {{ loading ? "Загружаем результаты…" : rl.portfolio?.error || "Портфель появится после успешной проверки агентов." }}
        </p>
        <div class="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-border pt-3 text-xs">
          <span class="text-muted-foreground">Цель Sharpe 5–10</span>
          <strong data-testid="rl-sharpe-target">{{ targetStatus }}</strong>
        </div>
        <p v-if="rl.portfolio?.ok" class="mt-2 text-xs text-muted-foreground">
          Кривая объединяет отдельные политики. Издержки перебалансировки между ними в ней отсутствуют.
        </p>
        <ul v-if="costs" class="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
          <li>Комиссия {{ pct(costs.fee_rate, 3) }}</li>
          <li>Проскальзывание {{ pct(costs.slippage, 3) }}</li>
          <li>Перенос лонга {{ pct(costs.overnight_borrow_rate) }} годовых</li>
          <li>Перенос шорта {{ pct(costs.overnight_short_rate) }} годовых</li>
        </ul>
      </Panel>

      <YearTarget :metrics="rl.portfolio?.trailing_year" indicative />
      <Panel title="Результаты агентов" body-class="!p-0">
        <template #actions>
          <Button type="button" variant="ghost" size="sm" :disabled="rl.boardLoading" @click="rl.loadBoard()">
            <RefreshCw class="h-4 w-4" /> Обновить
          </Button>
        </template>
        <p v-if="rl.boardError" class="px-3 py-2 text-xs text-destructive" role="alert">{{ rl.boardError }}</p>
        <p v-if="rl.leaderboard?.ok === false && rl.leaderboard?.error" class="px-3 py-2 text-xs text-destructive" role="alert">{{ rl.leaderboard.error }}</p>
        <p v-if="rl.board.length" class="px-3 py-2 text-xs text-muted-foreground">
          Порядок задаётся валидацией. Устойчивость учитывает разброс Sharpe между последовательными окнами.
        </p>
        <details v-if="rl.leaderboard?.coverage?.length" class="border-t border-border px-3 py-2 text-xs">
          <summary class="cursor-pointer">Покрытие выбранных бумаг · {{ rl.leaderboard.coverage.length }}</summary>
          <ul class="mt-2 max-h-56 space-y-1 overflow-y-auto text-muted-foreground">
            <li v-for="item in rl.leaderboard.coverage" :key="item.ticker">
              <strong class="text-foreground">{{ item.ticker }}</strong> · обучено {{ item.trained_agents }}/{{ item.requested_agents }}
              · проверено {{ item.validated_agents }}{{ item.portfolio_included ? ' · в портфеле' : '' }}
            </li>
          </ul>
        </details>
        <RlLeaderboard v-if="rl.board.length" :rows="rl.board" :selected="rl.selected" @select="rl.select" />
        <p v-else class="p-3 text-sm text-muted-foreground">
          {{ rl.boardLoading || loading ? "Загружаем…" : "Результатов пока нет." }}
        </p>
      </Panel>

      <Panel v-if="rl.selectedRow" :title="`Тест · ${rl.selectedRow.ticker ?? '—'} · ${rl.selectedRow.agent ?? '—'}`">
        <div class="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <Stat label="Sharpe" :value="num(rl.selectedRow.sharpe)" :tone="tone(rl.selectedRow.sharpe)" />
          <Stat label="Доходность" :value="pct(rl.selectedRow.ret)" :tone="tone(rl.selectedRow.ret)" />
          <Stat
            label="Пассивный лонг"
            :value="pct(rl.selectedRow.benchmark_ret ?? rl.selectedRow.buy_hold_ret)"
            :hint="rl.selectedRow.benchmark_ret != null ? `Sharpe ${num(rl.selectedRow.benchmark_sharpe)} · с издержками` : 'Без издержек'"
          />
          <Stat label="Исполненные заявки" :value="num(rl.selectedRow.n_orders, 0)" />
        </div>
        <p v-if="rl.selectedRow.fees_paid != null" class="mt-3 text-xs text-muted-foreground">
          Комиссии {{ money(rl.selectedRow.fees_paid) }} · перенос {{ money(rl.selectedRow.overnight_paid) }} · оборот {{ num(rl.selectedRow.turnover) }}× капитала
        </p>
        <p v-if="rl.selectedRow.bankrupt" class="mt-3 text-xs text-destructive">Капитал исчерпан.</p>
        <p v-if="rl.selectedRow.error" class="mt-3 text-sm text-destructive" role="alert">{{ rl.selectedRow.error }}</p>
        <p v-if="rl.sleeveLoading" class="mt-3 text-xs text-muted-foreground" role="status">Загружаем кривую капитала…</p>
        <p v-if="rl.sleeveError" class="mt-3 text-xs text-destructive" role="alert">Кривая капитала недоступна · {{ rl.sleeveError }}</p>
        <div v-if="rl.sleeveEquity.equity.length > 1" class="mt-4">
          <p class="mb-1 text-xs text-muted-foreground">{{ periodHint({ times: rl.sleeveEquity.time }) }}</p>
          <EquityChart :equity="rl.sleeveEquity.equity" :times="rl.sleeveEquity.time" :height="210" />
        </div>
        <div v-if="rl.selectedRow.policy" class="mt-4 flex flex-wrap items-center gap-2">
          <Button type="button" size="sm" variant="outline" :disabled="!!jobs.running" data-testid="rl-backtest" @click="runBacktest">
            Повторить бэктест
          </Button>
          <RouterLink v-if="runId" :to="{ name: 'simulations', query: { id: runId } }" class="text-sm text-primary hover:underline">
            Открыть результат
          </RouterLink>
        </div>
        <p v-if="backtestError || backtest?.status === 'failed'" class="mt-2 text-xs text-destructive" role="alert">
          {{ backtestError || backtest?.error || "Бэктест завершился ошибкой." }}
        </p>
        <p v-else-if="backtest?.status === 'queued' || backtest?.status === 'running'" class="mt-2 text-xs text-muted-foreground" role="status">
          Бэктест выполняется…
        </p>
        <details v-if="rl.selectedRow.checkpoint_validation?.length" class="mt-4 rounded-md border border-border p-3">
          <summary class="cursor-pointer text-sm font-medium">Контрольные точки обучения</summary>
          <ul class="mt-2 space-y-1 text-xs text-muted-foreground">
            <li v-for="point in rl.selectedRow.checkpoint_validation" :key="point.timesteps">
              {{ point.timesteps.toLocaleString('ru-RU') }} шагов · Sharpe {{ num(point.sharpe) }} · устойчивость {{ num(point.stability_sharpe) }}
              <strong v-if="point.timesteps === rl.selectedRow.selected_timesteps" class="text-primary"> · выбрана</strong>
            </li>
          </ul>
        </details>
        <ul v-if="rl.selectedRow.val_windows?.length" class="mt-4 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
          <li class="font-medium">Sharpe по окнам валидации</li>
          <li v-for="window in rl.selectedRow.val_windows" :key="window.start">{{ fmtDate(window.start) }}–{{ fmtDate(window.end) }} · {{ num(window.sharpe) }}</li>
        </ul>
      </Panel>
    </template>
  </div>
</template>
