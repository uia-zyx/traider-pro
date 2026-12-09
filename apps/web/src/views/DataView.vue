<script setup lang="ts">
import { computed, onMounted, ref, shallowRef } from "vue"
import { RefreshCw } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import Panel from "@/components/desk/Panel.vue"
import OhlcChart from "@/components/charts/OhlcChart.vue"
import { api, type Candle, type TickerInfo } from "@/lib/api"

const tickers = shallowRef<TickerInfo[]>([])
const selected = ref("")
const candles = shallowRef<Candle[]>([])
const query = ref("")
const source = ref<"moex" | "bcs">("moex")
const error = ref("")
const message = ref("")
const loading = ref(false)

const filtered = computed(() => {
  const q = query.value.trim().toUpperCase()
  if (!q) return tickers.value
  return tickers.value.filter((t) => t.ticker.includes(q))
})

async function refresh() {
  error.value = ""
  try {
    tickers.value = await api.listTickers()
    if (!selected.value && tickers.value[0]) {
      selected.value = tickers.value[0].ticker
      await loadChart()
    }
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  }
}

async function loadChart() {
  if (!selected.value) return
  loading.value = true
  try {
    const res = await api.ohlc(selected.value, 4000)
    candles.value = res.candles
  } catch (e) {
    candles.value = []
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    loading.value = false
  }
}

async function selectTicker(t: string) {
  selected.value = t
  await loadChart()
}

async function doFetch() {
  message.value = ""
  const t = selected.value.trim().toUpperCase()
  if (!t) return
  try {
    const res = await api.fetchTickers([t], { source: source.value })
    message.value = res.results
      .map((r) => `${r.ticker}: ${r.ok ? r.rows + " строк" : r.error}`)
      .join(" · ")
    await refresh()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  }
}

onMounted(refresh)
</script>

<template>
  <div class="grid h-full min-h-0 w-full gap-2 lg:grid-cols-[220px_minmax(0,1fr)]">
    <Panel title="Тикеры" class="min-h-[320px]" body-class="flex flex-col !p-2">
      <div class="mb-2 flex items-center gap-1.5">
        <Input v-model="query" placeholder="Поиск" class="flex-1" />
        <Button variant="ghost" size="icon" @click="refresh"><RefreshCw class="h-4 w-4" /></Button>
      </div>
      <div class="min-h-0 flex-1 space-y-0.5 overflow-auto">
        <button
          v-for="t in filtered"
          :key="t.ticker"
          type="button"
          class="w-full rounded-md px-2 py-1.5 text-left text-xs hover:bg-muted/50"
          :class="selected === t.ticker ? 'bg-primary/15 text-primary' : ''"
          @click="selectTicker(t.ticker)"
        >
          <span class="font-semibold tracking-wide">{{ t.ticker }}</span>
          <span class="ml-1 text-[10px] text-muted-foreground">{{ t.source }}</span>
        </button>
      </div>
      <div class="mt-2 space-y-1.5 border-t border-border pt-2">
        <div class="flex gap-1">
          <Button
            size="sm"
            class="flex-1"
            :variant="source === 'moex' ? 'default' : 'outline'"
            @click="source = 'moex'"
          >
            MOEX
          </Button>
          <Button
            size="sm"
            class="flex-1"
            :variant="source === 'bcs' ? 'default' : 'outline'"
            @click="source = 'bcs'"
          >
            BCS
          </Button>
        </div>
        <Button class="w-full" variant="secondary" size="sm" :disabled="!selected" @click="doFetch">
          Загрузить {{ selected || '' }}
        </Button>
      </div>
    </Panel>

    <Panel :title="selected || 'Chart'" body-class="!p-2">
      <p v-if="error" class="mb-1 text-xs text-destructive">{{ error }}</p>
      <p v-if="message" class="mb-1 text-xs text-muted-foreground">{{ message }}</p>
      <OhlcChart v-if="candles.length" :candles="candles" :height="420" />
      <p v-else class="py-20 text-center text-sm text-muted-foreground">
        {{ loading ? 'Загрузка…' : 'Нет свечей' }}
      </p>
    </Panel>
  </div>
</template>
