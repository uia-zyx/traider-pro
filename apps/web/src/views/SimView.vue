<script setup lang="ts">
import { computed, onMounted, ref, shallowRef, watch } from "vue"
import { useRoute } from "vue-router"
import { RefreshCw } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Badge from "@/components/ui/Badge.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import DataTable from "@/components/desk/DataTable.vue"
import EquityChart from "@/components/charts/EquityChart.vue"
import { api } from "@/lib/api"

type SimItem = Awaited<ReturnType<typeof api.listSims>>[number]

const route = useRoute()
const sims = shallowRef<SimItem[]>([])
const selected = ref("")
const detail = shallowRef<Record<string, unknown> | null>(null)
const equity = shallowRef<{ time: number[]; equity: number[] } | null>(null)
const trades = shallowRef<Array<Record<string, unknown>>>([])
const tradesTotal = ref(0)
const error = ref("")
const loading = ref(false)
let runRequest = 0

const metrics = computed(() => (detail.value?.metrics as Record<string, unknown>) || null)
const engine = computed(() => (metrics.value?.engine as Record<string, unknown>) || null)

function pct(x?: unknown) {
  const n = typeof x === "number" ? x : NaN
  if (!Number.isFinite(n)) return "—"
  return `${(n * 100).toFixed(1)}%`
}

function finiteFixed(value: unknown, digits: number) {
  const n = typeof value === "number" ? value : NaN
  return Number.isFinite(n) ? n.toFixed(digits) : "—"
}

function tradeTime(value: unknown) {
  if (value == null || value === "") return "—"
  const seconds = Number(value)
  if (!Number.isFinite(seconds)) return "—"
  const date = new Date(seconds * 1000)
  return Number.isNaN(date.getTime()) ? "—" : date.toLocaleString()
}

const tradeCols = [
  { key: "time", label: "Time" },
  { key: "ticker", label: "Ticker" },
  { key: "side", label: "Side" },
  { key: "qty", label: "Qty", align: "right" as const },
  { key: "price", label: "Px", align: "right" as const },
  { key: "score", label: "Score", align: "right" as const },
  { key: "weight", label: "W", align: "right" as const },
  { key: "equity", label: "Eq", align: "right" as const },
]

const tradeRows = computed(() =>
  trades.value.map((t) => ({
    time: tradeTime(t.time),
    ticker: t.ticker,
    side: t.side,
    qty: finiteFixed(t.qty, 0),
    price: finiteFixed(t.price, 2),
    score: finiteFixed(t.score, 3),
    weight: finiteFixed(t.weight, 2),
    equity: finiteFixed(t.equity, 0),
  })),
)

async function refresh() {
  error.value = ""
  try {
    sims.value = await api.listSims()
    const id = typeof route.query.id === "string" ? route.query.id : ""
    if (!selected.value) selected.value = id || sims.value[0]?.id || ""
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  }
}

async function loadRun(id: string) {
  const request = ++runRequest
  loading.value = Boolean(id)
  error.value = ""
  detail.value = null
  equity.value = null
  trades.value = []
  tradesTotal.value = 0
  if (!id) return
  try {
    const result = await api.getSim(id)
    if (request !== runRequest) return
    detail.value = result as unknown as Record<string, unknown>
    const [curve, fills] = await Promise.all([
      result.files.equity ? api.simEquity(id) : null,
      result.files.trades ? api.simTrades(id, 400) : null,
    ])
    if (request !== runRequest) return
    equity.value = curve
    trades.value = fills?.trades ?? []
    tradesTotal.value = fills?.total ?? 0
  } catch (e) {
    if (request === runRequest) error.value = e instanceof Error ? e.message : String(e)
  } finally {
    if (request === runRequest) loading.value = false
  }
}

watch(selected, (id) => void loadRun(id))
watch(() => route.query.id, (id) => {
  if (typeof id === "string") selected.value = id
})
onMounted(refresh)
</script>

<template>
  <div class="grid h-full min-h-0 w-full gap-2 lg:grid-cols-[220px_minmax(0,1fr)]">
    <Panel title="Прогоны" class="max-h-[80vh]" body-class="!p-1.5 overflow-auto">
      <template #actions>
        <Button variant="ghost" size="icon" @click="refresh"><RefreshCw class="h-4 w-4" /></Button>
      </template>
      <button
        v-for="s in sims"
        :key="s.id"
        type="button"
        class="mb-0.5 w-full rounded-md px-2 py-2 text-left text-xs hover:bg-muted/50"
        :class="selected === s.id ? 'bg-primary/15 text-primary' : ''"
        @click="selected = s.id"
      >
        <div class="flex items-center justify-between gap-1">
          <span class="truncate font-medium">{{ s.id }}</span>
          <Badge v-if="s.legacy" variant="secondary">old</Badge>
        </div>
        <div class="mt-0.5 desk-num text-[10px] text-muted-foreground">
          {{ pct(s.ret) }} · sh {{ s.sharpe?.toFixed?.(2) ?? '—' }}
        </div>
      </button>
      <p v-if="!sims.length" class="px-2 py-6 text-xs text-muted-foreground">
        Нет прогонов — Backtest на Пайплайне
      </p>
    </Panel>

    <div class="flex min-h-0 flex-col gap-2 overflow-auto">
      <p v-if="error" class="text-sm text-destructive">{{ error }}</p>
      <p v-if="loading" class="text-xs text-muted-foreground">Загрузка…</p>

      <div v-if="metrics" class="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Panel body-class="!py-2.5"><Stat label="Return" :value="pct(metrics.ret)" :tone="Number(metrics.ret) >= 0 ? 'buy' : 'sell'" /></Panel>
        <Panel body-class="!py-2.5"><Stat label="Sharpe" :value="Number(metrics.sharpe || 0).toFixed(2)" /></Panel>
        <Panel body-class="!py-2.5"><Stat label="MaxDD" :value="pct(metrics.max_dd)" tone="sell" /></Panel>
        <Panel body-class="!py-2.5"><Stat label="Сделки" :value="(metrics.n_trades as number | string | undefined) ?? '—'" /></Panel>
      </div>

      <div v-if="engine" class="flex flex-wrap gap-1.5">
        <Badge variant="outline" class="normal-case tracking-normal">lev {{ engine.leverage ?? '—' }}</Badge>
        <Badge v-if="engine.margin_mode" variant="outline" class="normal-case tracking-normal">{{ engine.margin_mode }}</Badge>
        <Badge variant="outline" class="normal-case tracking-normal">topk {{ engine.topk_long }}/{{ engine.topk_short }}</Badge>
        <Badge variant="outline" class="normal-case tracking-normal">reb {{ engine.rebalance_every }}</Badge>
        <Badge variant="outline" class="normal-case tracking-normal">{{ engine.rank_mode || 'rank' }}</Badge>
        <Badge v-if="engine.allow_short" variant="secondary">short</Badge>
      </div>

      <Panel v-if="equity" title="Equity" body-class="!p-2">
        <EquityChart :times="equity.time" :equity="equity.equity" :height="260" />
      </Panel>

      <Panel :title="`Сделки · ${trades.length}/${tradesTotal}`" body-class="!p-0">
        <DataTable
          :columns="tradeCols"
          :rows="tradeRows"
          dense
          max-height="320px"
          empty="Нет файла сделок — перезапустите backtest"
        >
          <template #cell-side="{ value }">
            <span :class="value === 'buy' ? 'buy' : 'sell'">{{ value }}</span>
          </template>
        </DataTable>
      </Panel>

      <Panel v-if="metrics" title="Metrics JSON" body-class="!p-0">
        <pre class="max-h-40 overflow-auto p-3 font-mono text-[10px] text-muted-foreground">{{ JSON.stringify(metrics, null, 2) }}</pre>
      </Panel>
    </div>
  </div>
</template>
