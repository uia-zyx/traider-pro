<script setup lang="ts">
import { computed, onMounted, ref, shallowRef, watch } from "vue"
import { Download, RefreshCw, Search } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import { api, type TickerInfo } from "@/lib/api"

const selected = defineModel<string[]>({ required: true })

const props = withDefaults(
  defineProps<{
    /** 0 / omitted = без лимита на число выбранных тикеров */
    max?: number
    label?: string
    autoDefaults?: boolean
    hint?: string
    enableUniverse?: boolean
    enableFetch?: boolean
    /** Автоскачивание при выборе тикера без локальных данных */
    autoFetch?: boolean
    lookbackDays?: number
    /** MOEX/BCS base interval for cache (1 or 10 for Lab train). */
    interval?: number
  }>(),
  {
    max: 0,
    label: "Акции",
    autoDefaults: true,
    hint: "",
    enableUniverse: true,
    enableFetch: true,
    autoFetch: true,
    lookbackDays: 1200,
    interval: 10,
  },
)

const all = shallowRef<TickerInfo[]>([])
const universe = shallowRef<Array<{ ticker: string; name?: string; source?: string }>>([])
const query = ref("")
const tickerText = ref("")
const tickerError = ref("")
const loading = ref(false)
const fetching = ref(false)
const error = ref("")
const message = ref("")
let fetchTimer: ReturnType<typeof setTimeout> | undefined

const unlimited = computed(() => !props.max || props.max <= 0)

const byTicker = computed(() => {
  const map = new Map<string, TickerInfo & { name?: string }>()
  for (const u of universe.value) {
    const t = u.ticker.toUpperCase()
    map.set(t, { ticker: t, source: "universe", name: u.name })
  }
  for (const t of all.value) {
    const key = t.ticker.toUpperCase()
    const prev = map.get(key)
    map.set(key, {
      ...t,
      ticker: key,
      name: prev?.name,
      // local cache wins over bare universe
      source: t.source || "backup",
    })
  }
  for (const raw of selected.value) {
    const t = raw.toUpperCase()
    if (!map.has(t)) map.set(t, { ticker: t, source: "missing" })
  }
  return map
})

const filtered = computed(() => {
  const q = query.value.trim().toUpperCase()
  const list = [...byTicker.value.values()].sort((a, b) => {
    const aSel = selected.value.includes(a.ticker) ? 0 : 1
    const bSel = selected.value.includes(b.ticker) ? 0 : 1
    if (aSel !== bSel) return aSel - bSel
    return a.ticker.localeCompare(b.ticker)
  })
  if (!q) return list
  return list.filter(
    (t) =>
      t.ticker.includes(q) ||
      String((t as { name?: string }).name || "")
        .toUpperCase()
        .includes(q),
  )
})

const missingSelected = computed(() =>
  selected.value.filter((t) => {
    const info = byTicker.value.get(t)
    return !info || info.source === "missing" || info.source === "universe"
  }),
)

const sourceLabel = (s?: string) => {
  if (s === "upload") return "файл"
  if (s === "backup") return "кэш"
  if (s === "universe") return "биржа"
  if (s === "missing") return "нет"
  return s || "биржа"
}

async function loadLocal() {
  all.value = await api.listTickers()
}

async function loadUniverse(q?: string) {
  if (!props.enableUniverse) return
  const res = await api.liveUniverse({
    q: q?.trim() || undefined,
    limit: 10000,
    force: false,
  })
  universe.value = (res.instruments || []).map((i) => ({
    ticker: String(i.ticker).toUpperCase(),
    name: i.name,
    source: i.source || "universe",
  }))
}

async function load() {
  loading.value = true
  error.value = ""
  message.value = ""
  try {
    await Promise.all([loadLocal(), loadUniverse(query.value)])
    if (props.autoDefaults && !selected.value.length) {
      const defaults = [
        "SBER",
        "LKOH",
        "GMKN",
        "NVTK",
        "PLZL",
        "MTSS",
        "MOEX",
        "NLMK",
        "CHMF",
        "TATN",
      ].filter((t) => byTicker.value.has(t))
      if (defaults.length) selected.value = defaults
      else selected.value = universe.value.slice(0, 10).map((t) => t.ticker)
    }
    message.value = `Биржа: ${universe.value.length} · локально: ${all.value.length}`
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    loading.value = false
  }
}

function scheduleAutoFetch() {
  if (!props.autoFetch || !props.enableFetch) return
  if (fetchTimer) clearTimeout(fetchTimer)
  fetchTimer = setTimeout(() => {
    void fetchMissing()
  }, 400)
}

function toggle(ticker: string) {
  const t = ticker.toUpperCase()
  if (selected.value.includes(t)) {
    selected.value = selected.value.filter((x) => x !== t)
    return
  }
  if (!unlimited.value && selected.value.length >= props.max) return
  selected.value = [...selected.value, t]
  const info = byTicker.value.get(t)
  if (!info || info.source === "missing" || info.source === "universe") {
    scheduleAutoFetch()
  }
}

function selectAllFiltered() {
  const next = new Set(selected.value)
  for (const t of filtered.value) {
    if (!unlimited.value && next.size >= props.max) break
    next.add(t.ticker)
  }
  selected.value = [...next]
  scheduleAutoFetch()
}

function addTickers() {
  const values = tickerText.value.toUpperCase().split(/[\s,;]+/).filter(Boolean)
  const invalid = values.filter((ticker) => !/^[A-Z0-9][A-Z0-9_.-]{0,31}$/.test(ticker))
  if (invalid.length) {
    tickerError.value = `Проверьте символы: ${invalid.join(", ")}`
    return
  }
  tickerError.value = ""
  const merged = [...new Set([...selected.value, ...values])]
  selected.value = unlimited.value ? merged : merged.slice(0, props.max)
  tickerText.value = ""
  scheduleAutoFetch()
}

function clear() {
  selected.value = []
}

async function fetchMissing() {
  if (!props.enableFetch || !missingSelected.value.length) return
  fetching.value = true
  error.value = ""
  message.value = ""
  try {
    // batch in chunks to keep requests manageable
    const tickers = [...missingSelected.value]
    let ok = 0
    let fail = 0
    const chunk = 40
    for (let i = 0; i < tickers.length; i += chunk) {
      const part = tickers.slice(i, i + chunk)
      const res = await api.fetchTickers(part, {
        lookback_days: props.lookbackDays,
        interval: props.interval || 10,
        source: "moex",
      })
      ok += (res.results || []).filter((r) => r.ok).length
      fail += (res.results || []).filter((r) => !r.ok).length
    }
    message.value = `Скачано с MOEX: ${ok}` + (fail ? `, ошибок ${fail}` : "")
    await loadLocal()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    fetching.value = false
  }
}

watch(query, () => {
  void loadUniverse(query.value).catch(() => undefined)
})

onMounted(load)

defineExpose({ load, all, fetchMissing, missingSelected })
</script>

<template>
  <div class="space-y-2" data-testid="ticker-picker">
    <div class="flex items-center justify-between gap-2">
      <p class="text-sm text-muted-foreground">
        {{ label }}
        <span class="text-foreground">({{ selected.length }})</span>
        <span v-if="!unlimited" class="text-[10px]"> / {{ max }}</span>
      </p>
      <div class="flex gap-1">
        <Button type="button" variant="ghost" size="sm" data-testid="ticker-select-all" @click="selectAllFiltered">
          Все
        </Button>
        <Button type="button" variant="ghost" size="sm" data-testid="ticker-clear" @click="clear">Сброс</Button>
        <Button type="button" variant="outline" size="icon" :disabled="loading" data-testid="ticker-reload" @click="load">
          <RefreshCw class="h-4 w-4" />
        </Button>
      </div>
    </div>
    <div class="relative">
      <Search class="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
      <Input
        v-model="query"
        class="pl-9"
        placeholder="Поиск по MOEX / названию…"
        data-testid="ticker-search"
      />
    </div>
    <div class="flex gap-2">
      <Input
        v-model="tickerText" class="min-w-0 flex-1" aria-label="Список тикеров"
        placeholder="SBER, LKOH, GAZP" data-testid="ticker-paste" @keydown.enter.prevent="addTickers"
      />
      <Button type="button" variant="outline" :disabled="!tickerText.trim()" @click="addTickers">Добавить</Button>
    </div>
    <p v-if="tickerError" class="text-xs text-destructive" role="alert">{{ tickerError }}</p>
    <p v-if="hint" class="text-[11px] text-muted-foreground">{{ hint }}</p>
    <p v-if="error" class="text-xs text-destructive">{{ error }}</p>
    <p v-else-if="message" class="text-xs text-muted-foreground">{{ message }}</p>
    <p v-else-if="loading" class="text-xs text-muted-foreground">Загрузка биржевого списка…</p>
    <div class="max-h-72 overflow-auto rounded-md border p-2">
      <div class="flex flex-wrap gap-1.5">
        <button
          v-for="t in filtered"
          :key="t.ticker"
          type="button"
          class="rounded-md border px-2 py-1 text-xs transition-colors"
          :data-testid="`ticker-chip-${t.ticker}`"
          :class="
            selected.includes(t.ticker)
              ? t.source === 'missing' || t.source === 'universe'
                ? 'border-amber-400/60 bg-amber-500/20 text-amber-100'
                : 'border-primary bg-primary text-primary-foreground'
              : 'hover:bg-accent'
          "
          @click="toggle(t.ticker)"
        >
          {{ t.ticker }}
          <span class="opacity-70">· {{ sourceLabel(t.source) }}</span>
        </button>
      </div>
      <p v-if="!filtered.length && !loading" class="py-4 text-center text-xs text-muted-foreground">
        Ничего не найдено — уточните запрос или обновите список
      </p>
    </div>
    <Button
      v-if="enableFetch && missingSelected.length"
      type="button"
      variant="secondary"
      class="w-full"
      :disabled="fetching"
      data-testid="ticker-fetch"
      @click="fetchMissing"
    >
      <Download class="h-4 w-4" />
      {{ fetching ? 'Скачивание…' : `Скачать с MOEX (${missingSelected.length})` }}
    </Button>
  </div>
</template>
