<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, shallowRef, watch } from "vue"
import { RefreshCw } from "lucide-vue-next"
import OhlcChart from "@/components/charts/OhlcChart.vue"
import Panel from "@/components/desk/Panel.vue"
import Button from "@/components/ui/Button.vue"
import { marketApi, type MarketProvider, type MarketSeries } from "@/lib/markets"

const providers = ref<MarketProvider[]>([])
const providerId = ref("")
const symbol = ref("")
const interval = ref("1h")
const result = shallowRef<MarketSeries | null>(null)
const selectedTime = ref<number | null>(null)
const loadingProviders = ref(false)
const loadingChart = ref(false)
const providerError = ref("")
const chartError = ref("")
const provider = computed(() => providers.value.find((item) => item.id === providerId.value))
const chartProvider = computed(() => providers.value.find((item) => item.id === result.value?.provider))
const latest = computed(() => result.value?.candles.at(-1))
const selected = computed(() => result.value?.candles.find((bar) => bar.time === selectedTime.value) ?? latest.value)
const change = computed(() => {
  const prior = result.value?.candles.at(-2)
  return prior && latest.value ? latest.value.close / prior.close - 1 : null
})
const marketLabels = { equities: "Акции", crypto: "Криптовалюты" }
const intervals: Record<string, string> = {
  "1m": "1 мин", "5m": "5 мин", "10m": "10 мин", "15m": "15 мин",
  "30m": "30 мин", "1h": "1 час", "4h": "4 часа", "1d": "1 день",
}
const prices = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 8 })
const percentages = new Intl.NumberFormat("ru-RU", {
  style: "percent", maximumFractionDigits: 2, signDisplay: "exceptZero",
})
const displayTime = new Intl.DateTimeFormat("ru-RU", { dateStyle: "medium", timeStyle: "short" })
let providerRequest: AbortController | null = null
let candleRequest: AbortController | null = null

watch(provider, (item) => {
  candleRequest?.abort()
  loadingChart.value = false
  chartError.value = ""
  result.value = null
  selectedTime.value = null
  if (item) {
    symbol.value = item.examples[0] ?? ""
    interval.value = item.intervals.includes("1h") ? "1h" : item.intervals[0] ?? ""
    void loadCandles()
  }
})

async function loadProviders() {
  providerRequest?.abort()
  const controller = new AbortController()
  providerRequest = controller
  loadingProviders.value = true
  providerError.value = ""
  try {
    const data = await marketApi.providers(controller.signal)
    if (controller.signal.aborted) return
    providers.value = data.providers
    providerId.value = data.providers[0]?.id ?? ""
    if (!providerId.value) providerError.value = "Список провайдеров пуст"
  } catch (error) {
    if (!controller.signal.aborted) providerError.value = String((error as Error).message ?? error)
  } finally {
    if (!controller.signal.aborted) loadingProviders.value = false
  }
}

async function loadCandles() {
  const ticker = symbol.value.trim().toUpperCase()
  if (!provider.value || !/^[A-Z0-9._-]{1,24}$/.test(ticker)) {
    chartError.value = "Введите символ инструмента в формате выбранного провайдера"
    return
  }
  candleRequest?.abort()
  const controller = new AbortController()
  candleRequest = controller
  loadingChart.value = true
  chartError.value = ""
  result.value = null
  selectedTime.value = null
  try {
    const series = await marketApi.candles(providerId.value, ticker, interval.value, controller.signal)
    if (!controller.signal.aborted) result.value = series
  } catch (error) {
    if (!controller.signal.aborted) chartError.value = String((error as Error).message ?? error)
  } finally {
    if (!controller.signal.aborted) loadingChart.value = false
  }
}

function showExample(example: string) {
  symbol.value = example
  void loadCandles()
}

onMounted(loadProviders)
onUnmounted(() => {
  providerRequest?.abort()
  candleRequest?.abort()
})
</script>

<template>
  <div class="mx-auto w-full max-w-[1320px] space-y-4 pb-8">
    <header>
      <h1 class="text-2xl font-semibold tracking-tight">Рынки</h1>
      <p class="mt-1 text-sm text-muted-foreground">Графики акций и криптовалют по закрытым свечам.</p>
    </header>

    <Panel title="Инструмент">
      <div v-if="loadingProviders" class="py-2 text-sm text-muted-foreground" role="status">Загружаем провайдеров…</div>
      <div v-else-if="providerError" class="flex flex-wrap items-center gap-3 text-sm" role="alert">
        <span>{{ providerError }}</span>
        <Button type="button" variant="outline" @click="loadProviders">Повторить</Button>
      </div>
      <template v-else>
        <form class="grid gap-3 sm:grid-cols-[1fr_1fr_1fr_auto]" @submit.prevent="loadCandles">
          <label class="flex min-w-0 flex-col gap-1.5 text-sm">
            <span class="text-muted-foreground">Провайдер</span>
            <select v-model="providerId" class="market-control">
              <option v-for="item in providers" :key="item.id" :value="item.id">
                {{ item.name }} · {{ marketLabels[item.market] }}
              </option>
            </select>
          </label>
          <label class="flex min-w-0 flex-col gap-1.5 text-sm">
            <span class="text-muted-foreground">Инструмент</span>
            <input v-model="symbol" class="market-control uppercase" maxlength="24" autocomplete="off" required />
          </label>
          <label class="flex min-w-0 flex-col gap-1.5 text-sm">
            <span class="text-muted-foreground">Таймфрейм</span>
            <select v-model="interval" class="market-control" @change="loadCandles">
              <option v-for="key in provider?.intervals" :key="key" :value="key">{{ intervals[key] ?? key }}</option>
            </select>
          </label>
          <Button type="submit" class="self-end" :disabled="loadingChart">
            <RefreshCw class="mr-2 size-4" :class="{ 'animate-spin': loadingChart }" />
            Загрузить
          </Button>
        </form>
        <div v-if="provider?.examples.length" class="mt-3 flex flex-wrap items-center gap-2 text-xs">
          <span class="text-muted-foreground">Популярные</span>
          <button
            v-for="example in provider.examples" :key="example" type="button"
            class="rounded-md border border-border px-2.5 py-1 font-medium hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring"
            @click="showExample(example)"
          >{{ example }}</button>
        </div>
      </template>
    </Panel>

    <Panel v-if="chartError" title="Свечи">
      <p class="py-2 text-sm" role="alert">{{ chartError }}</p>
    </Panel>
    <Panel v-else-if="loadingChart" title="Свечи">
      <p class="grid min-h-56 place-items-center text-sm text-muted-foreground" role="status">Загружаем свечи…</p>
    </Panel>
    <Panel v-else-if="result && latest && selected" :title="result.symbol">
      <template #actions>
        <span class="text-xs text-muted-foreground">{{ chartProvider?.name }} · {{ intervals[result.interval] }}</span>
      </template>
      <div class="flex flex-wrap items-end justify-between gap-3 pb-3">
        <div>
          <p class="text-xs text-muted-foreground">Последняя цена закрытия</p>
          <p class="text-2xl font-semibold tabular-nums">{{ prices.format(latest.close) }}</p>
        </div>
        <span v-if="change !== null" class="text-sm font-medium tabular-nums">
          {{ percentages.format(change) }} <span class="text-muted-foreground">за свечу</span>
        </span>
        <span
          v-if="result.source === 'archive'" class="rounded-md bg-muted px-2 py-1 text-xs text-muted-foreground"
        >Локальный архив · {{ displayTime.format(new Date(latest.time * 1000)) }}</span>
      </div>
      <OhlcChart
        :key="`${result.provider}-${result.symbol}-${result.interval}`"
        :candles="result.candles" :ticker="result.symbol" :height="415" :indicators="false"
        @bar-click="selectedTime = $event.time"
      />
      <div class="mt-3 border-t border-border pt-3">
        <p class="text-xs text-muted-foreground">
          Свеча {{ displayTime.format(new Date(selected.time * 1000)) }} · {{ result.candles.length }} баров на графике
        </p>
        <dl class="mt-2 grid grid-cols-2 gap-3 text-sm sm:grid-cols-5">
          <div v-for="item in [
            { label: 'Открытие', value: selected.open }, { label: 'Максимум', value: selected.high },
            { label: 'Минимум', value: selected.low }, { label: 'Закрытие', value: selected.close },
            { label: 'Объём', value: selected.volume },
          ]" :key="item.label">
            <dt class="text-xs text-muted-foreground">{{ item.label }}</dt>
            <dd class="font-medium tabular-nums">{{ prices.format(item.value) }}</dd>
          </div>
        </dl>
      </div>
    </Panel>
  </div>
</template>

<style scoped>
.market-control {
  @apply min-w-0 rounded-xl border border-border bg-background px-3 outline-none focus-visible:ring-2 focus-visible:ring-ring;
  height: 2.5rem;
}
</style>
