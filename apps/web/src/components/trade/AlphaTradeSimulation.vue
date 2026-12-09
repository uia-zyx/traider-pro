<script setup lang="ts">
import { computed, onBeforeUnmount, ref, shallowRef } from "vue"
import EquityChart from "@/components/charts/EquityChart.vue"
import DataTable from "@/components/desk/DataTable.vue"
import Stat from "@/components/desk/Stat.vue"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import { api } from "@/lib/api"
import { num, toNum } from "@/lib/format"

const props = defineProps<{
  settings: Omit<Parameters<typeof api.autoLiveSimulate>[0], "date_from" | "date_to">
  disabled: boolean
}>()
const localDay = (date: Date) => new Intl.DateTimeFormat("sv-SE", { timeZone: "Europe/Moscow" }).format(date)
const now = new Date()
const from = ref(localDay(new Date(now.getTime() - 30 * 86_400_000)))
const to = ref(localDay(now))
const busy = ref(false)
const error = ref("")
const metrics = shallowRef<Record<string, unknown> | null>(null)
const curve = shallowRef<{ time: number[]; equity: number[] } | null>(null)
const trades = shallowRef<Array<Record<string, unknown>>>([])
const total = ref(0)
let disposed = false

const columns = [
  { key: "time", label: "Время" },
  { key: "ticker", label: "Тикер" },
  { key: "side", label: "Сторона" },
  { key: "qty", label: "Кол-во", align: "right" as const },
  { key: "price", label: "Цена", align: "right" as const },
  { key: "equity", label: "Капитал", align: "right" as const },
]
const rows = computed(() => trades.value.map((row) => ({
  time: Number.isFinite(Number(row.time)) ? new Date(Number(row.time) * 1000).toLocaleString("ru-RU") : "—",
  ticker: String(row.ticker ?? "—"),
  side: String(row.side ?? "—"),
  qty: num(toNum(row.qty), 0),
  price: num(toNum(row.price), 2),
  equity: num(toNum(row.equity), 0),
})))

function pct(value: unknown) {
  const number = toNum(value)
  return number == null ? "—" : `${(number * 100).toFixed(1)}%`
}

async function run() {
  error.value = ""
  if (props.disabled || busy.value) return
  if (!from.value || !to.value || from.value > to.value) {
    error.value = "Укажите даты в хронологическом порядке."
    return
  }
  busy.value = true
  metrics.value = null
  curve.value = null
  trades.value = []
  total.value = 0
  try {
    const result = await api.autoLiveSimulate({ ...props.settings, date_from: from.value, date_to: to.value })
    const [equity, tradePage] = await Promise.all([
      result.equity ?? (result.run_id ? api.simEquity(result.run_id).catch(() => null) : null),
      result.trades == null && result.run_id ? api.simTrades(result.run_id, 400).catch(() => null) : null,
    ])
    if (disposed) return
    metrics.value = result.metrics ?? null
    curve.value = equity
    trades.value = result.trades ?? tradePage?.trades ?? []
    total.value = Number(result.trades_total ?? tradePage?.total ?? trades.value.length)
  } catch (e) {
    if (!disposed) error.value = e instanceof Error ? e.message : String(e)
  } finally {
    if (!disposed) busy.value = false
  }
}

onBeforeUnmount(() => { disposed = true })
</script>

<template>
  <details class="space-y-2 rounded-lg border border-border px-3 py-2" data-testid="trade-auto-sim">
    <summary class="cursor-pointer text-sm font-medium">Историческая симуляция</summary>
    <div class="mt-3 grid gap-2 sm:grid-cols-2">
      <label class="grid gap-1 text-xs">
        С
        <Input v-model="from" type="date" data-testid="trade-sim-from" />
      </label>
      <label class="grid gap-1 text-xs">
        По
        <Input v-model="to" type="date" data-testid="trade-sim-to" />
      </label>
    </div>
    <Button size="sm" variant="outline" :disabled="busy || disabled" data-testid="trade-sim-run" @click="run">
      {{ busy ? 'Рассчитываем…' : 'Запустить симуляцию' }}
    </Button>
    <p v-if="error" role="alert" class="text-xs text-destructive">{{ error }}</p>
    <div v-if="metrics" class="grid grid-cols-2 gap-2 sm:grid-cols-4">
      <Stat label="Доходность" :value="pct(metrics.ret)" />
      <Stat label="Sharpe" :value="num(toNum(metrics.sharpe), 2)" />
      <Stat label="Просадка" :value="pct(metrics.max_dd)" />
      <Stat label="Сделки" :value="total" />
    </div>
    <EquityChart v-if="curve?.equity.length" :times="curve.time" :equity="curve.equity" :height="180" />
    <DataTable v-if="rows.length" :columns="columns" :rows="rows" />
  </details>
</template>
