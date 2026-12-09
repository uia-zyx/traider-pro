<script setup lang="ts">
import { computed, onMounted, ref, shallowRef } from "vue"
import { RouterLink } from "vue-router"
import { Search, X } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import Badge from "@/components/ui/Badge.vue"
import Panel from "@/components/desk/Panel.vue"
import { api } from "@/lib/api"

const q = ref("")
const busy = ref(false)
const boardBusy = ref(false)
const error = ref("")
const saveMsg = ref("")
const dirty = ref(false)
const board = shallowRef<Array<{ ticker: string; name?: string; price?: number | null }>>([])
const watch = ref<string[]>([])
const trade = ref<string[]>([])
const defaultSignal = ref("alpha")
const virtualCash = ref(1_000_000)
const defaultLeverage = ref(1)

const signalOptions = [
  { value: "note_torch", label: "Умная модель" },
  { value: "alpha", label: "Классическая" },
]

const filtered = computed(() => {
  const s = q.value.trim().toUpperCase()
  const rows = board.value
  if (!s) return rows.slice(0, 100)
  return rows
    .filter(
      (r) =>
        r.ticker.includes(s) ||
        String(r.name || "")
          .toUpperCase()
          .includes(s),
    )
    .slice(0, 100)
})

async function loadPrefs() {
  const prefs = await api.platformPrefs()
  watch.value = [...(prefs.watch_tickers || [])]
  trade.value = [...(prefs.trade_tickers || [])]
  defaultSignal.value = String(prefs.default_signal || "alpha")
  virtualCash.value = Number(prefs.virtual_cash) || 1_000_000
  defaultLeverage.value = Math.round(Number(prefs.default_leverage) || 1)
  dirty.value = false
}

async function loadBoard(force = false) {
  boardBusy.value = true
  try {
    const uni = await api.liveUniverse({ limit: 400, force }).catch(() => null)
    const instruments = (uni?.instruments || []) as Array<Record<string, unknown>>
    board.value = instruments
      .map((r) => ({
        ticker: String(r.ticker || "").toUpperCase(),
        name: r.name != null ? String(r.name) : undefined,
        price: r.price != null ? Number(r.price) : null,
      }))
      .filter((r) => r.ticker)
  } finally {
    boardBusy.value = false
  }
}

async function load(forceBoard = false) {
  busy.value = true
  error.value = ""
  try {
    await loadPrefs()
    busy.value = false
    await loadBoard(forceBoard)
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
    busy.value = false
  }
}

function markDirty() {
  dirty.value = true
  saveMsg.value = ""
}

function toggle(list: "watch" | "trade", ticker: string) {
  const arr = list === "watch" ? watch : trade
  const t = ticker.toUpperCase()
  arr.value = arr.value.includes(t) ? arr.value.filter((x) => x !== t) : [...arr.value, t]
  markDirty()
}

async function save() {
  busy.value = true
  error.value = ""
  saveMsg.value = ""
  try {
    await api.savePlatformPrefs({
      watch_tickers: watch.value,
      trade_tickers: trade.value,
      default_signal: defaultSignal.value,
      virtual_cash: virtualCash.value,
      default_leverage: defaultLeverage.value,
    })
    try {
      localStorage.setItem("traider_trade_signal", defaultSignal.value)
    } catch {
      /* ignore */
    }
    window.dispatchEvent(new CustomEvent("traider-prefs-updated"))
    dirty.value = false
    saveMsg.value = "Сохранено"
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = false
  }
}

onMounted(() => {
  void load()
})
</script>

<template>
  <div class="flex w-full flex-col gap-4 pb-10 pt-1 lg:max-w-4xl" data-testid="universe-view">
    <div class="flex flex-wrap items-end justify-between gap-2">
      <div>
        <h1 class="text-lg font-semibold tracking-tight">Акции</h1>
        <p class="text-xs text-muted-foreground">Списки для терминала и авто · на сервере</p>
      </div>
      <div class="flex gap-2">
        <Button
          variant="outline"
          size="sm"
          :disabled="busy || boardBusy"
          @click="load(true)"
        >
          {{ boardBusy ? "…" : "Обновить" }}
        </Button>
        <Button size="sm" :disabled="busy || !dirty" data-testid="universe-save" @click="save">
          Сохранить
        </Button>
      </div>
    </div>

    <Panel body-class="space-y-3">
      <div class="relative">
        <Search class="pointer-events-none absolute left-2 top-2.5 h-3.5 w-3.5 text-muted-foreground" />
        <Input v-model="q" class="pl-8 normal-case" placeholder="Поиск…" />
      </div>

      <div class="grid gap-2 sm:grid-cols-2">
        <div>
          <p class="mb-1 text-[10px] uppercase text-muted-foreground">Терминал · {{ watch.length }}</p>
          <div class="flex min-h-9 flex-wrap gap-1 rounded-md border border-border p-1.5">
            <Badge
              v-for="t in watch"
              :key="'w' + t"
              variant="outline"
              class="cursor-pointer gap-1 normal-case tracking-normal"
              @click="toggle('watch', t)"
            >
              {{ t }} <X class="h-3 w-3 opacity-50" />
            </Badge>
            <span v-if="!watch.length" class="px-1 text-[11px] text-muted-foreground">пусто</span>
          </div>
        </div>
        <div>
          <p class="mb-1 text-[10px] uppercase text-muted-foreground">Авто · {{ trade.length }}</p>
          <div class="flex min-h-9 flex-wrap gap-1 rounded-md border border-border p-1.5">
            <Badge
              v-for="t in trade"
              :key="'t' + t"
              variant="outline"
              class="cursor-pointer gap-1 normal-case tracking-normal"
              @click="toggle('trade', t)"
            >
              {{ t }} <X class="h-3 w-3 opacity-50" />
            </Badge>
            <span v-if="!trade.length" class="px-1 text-[11px] text-muted-foreground">пусто</span>
          </div>
        </div>
      </div>

      <div class="max-h-[20rem] overflow-auto rounded-md border border-border">
        <div
          v-for="r in filtered"
          :key="r.ticker"
          class="flex items-center gap-2 border-b border-border px-2 py-1.5 last:border-0"
        >
          <span class="w-14 text-sm font-semibold">{{ r.ticker }}</span>
          <span class="min-w-0 flex-1 truncate text-[11px] text-muted-foreground">{{ r.name || '' }}</span>
          <button
            type="button"
            class="rounded px-2 py-0.5 text-[11px]"
            :class="watch.includes(r.ticker) ? 'bg-primary/15 text-primary' : 'text-muted-foreground hover:bg-muted/40'"
            @click="toggle('watch', r.ticker)"
          >
            {{ watch.includes(r.ticker) ? 'терм. ✓' : '+ терм.' }}
          </button>
          <button
            type="button"
            class="rounded px-2 py-0.5 text-[11px]"
            :class="trade.includes(r.ticker) ? 'bg-primary/15 text-primary' : 'text-muted-foreground hover:bg-muted/40'"
            @click="toggle('trade', r.ticker)"
          >
            {{ trade.includes(r.ticker) ? 'авто ✓' : '+ авто' }}
          </button>
        </div>
        <p v-if="!filtered.length" class="px-3 py-6 text-center text-xs text-muted-foreground">
          {{ boardBusy || busy ? 'Загрузка…' : 'Нет совпадений' }}
        </p>
      </div>
    </Panel>

    <Panel title="По умолчанию" body-class="grid gap-3 sm:grid-cols-3">
      <label class="text-[10px] uppercase text-muted-foreground">
        Модель
        <select
          v-model="defaultSignal"
          class="mt-1 flex h-9 w-full rounded-md border border-input bg-muted/30 px-2 text-sm normal-case text-foreground"
          @change="markDirty"
        >
          <option v-for="o in signalOptions" :key="o.value" :value="o.value">{{ o.label }}</option>
        </select>
      </label>
      <label class="text-[10px] uppercase text-muted-foreground">
        Кэш ₽
        <Input
          v-model.number="virtualCash"
          type="number"
          class="mt-1"
          @update:model-value="markDirty"
        />
      </label>
      <label class="text-[10px] uppercase text-muted-foreground">
        Плечо ×{{ defaultLeverage }}
        <input
          v-model.number="defaultLeverage"
          type="range"
          min="1"
          max="10"
          step="1"
          class="mt-3 w-full accent-primary"
          @input="markDirty"
        />
      </label>
    </Panel>

    <p v-if="error" class="text-sm text-destructive">{{ error }}</p>
    <p v-else-if="saveMsg" class="text-sm text-primary">{{ saveMsg }}</p>
    <p v-else-if="dirty" class="text-xs text-warn">Не сохранено</p>

    <p class="text-xs text-muted-foreground">
      БКС-токен —
      <RouterLink to="/settings" class="text-primary hover:underline">Настройки</RouterLink>
    </p>
  </div>
</template>
