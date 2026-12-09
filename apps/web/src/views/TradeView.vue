<script setup lang="ts">
import { computed, defineAsyncComponent, onBeforeUnmount, onMounted, ref, shallowRef, watch } from "vue"
import { RouterLink, useRoute, useRouter } from "vue-router"
import Button from "@/components/ui/Button.vue"
import Badge from "@/components/ui/Badge.vue"
import ConfirmBar from "@/components/desk/ConfirmBar.vue"
import DataTable from "@/components/desk/DataTable.vue"
import AlphaTradeOptions from "@/components/trade/AlphaTradeOptions.vue"
import AlphaTradeSimulation from "@/components/trade/AlphaTradeSimulation.vue"
import TradeModelPicker from "@/components/trade/TradeModelPicker.vue"
import TradeSignalSnapshot from "@/components/trade/TradeSignalSnapshot.vue"
import { api, type ModelCatalogEntry } from "@/lib/api"
import { num, toNum } from "@/lib/format"

const LiveTerminal = defineAsyncComponent(() => import("@/views/LiveView.vue"))
const route = useRoute()
const router = useRouter()
const workMode = computed(() => route.query.mode === "auto" ? "auto" : "manual")
const savedModelKey = "traider_catalog_model"
const savedModel = ref("")
try {
  savedModel.value = window.localStorage.getItem(savedModelKey) ?? ""
} catch {
  // The URL remains the selection source when browser storage is unavailable.
}
const explicitModel = computed(() => Object.hasOwn(route.query, "model"))
const requestedModel = computed(() => {
  if (!explicitModel.value) return savedModel.value
  return typeof route.query.model === "string" ? route.query.model : ""
})
const models = shallowRef<ModelCatalogEntry[]>([])
const catalogLoading = ref(true)
const catalogError = ref("")
const selected = computed(() => models.value.find((entry) => entry.id === requestedModel.value) ?? null)
const staleSelection = computed(() =>
  !catalogLoading.value && !catalogError.value && Boolean(explicitModel.value || requestedModel.value) && !selected.value,
)
const alphaSignal = computed(() => selected.value?.kind === "alpha" && selected.value.capabilities.signal ? selected.value : null)
const noteSignal = computed(() => selected.value?.kind === "note_torch" && selected.value.capabilities.signal ? selected.value : null)
const autoModel = computed(() => selected.value?.capabilities.auto ? selected.value : null)
const alphaAuto = computed(() => autoModel.value?.kind === "alpha")

const account = ref<"virtual" | "real">("virtual")
const status = shallowRef<Record<string, unknown> | null>(null)
const auto = shallowRef<Record<string, unknown> | null>(null)
const connected = computed(() => Boolean(status.value?.connected))
const autoRunning = computed(() => Boolean(auto.value?.running))
const runningModel = computed(() => {
  const path = String(auto.value?.model_path ?? "").replaceAll("\\", "/")
  const id = typeof auto.value?.model_id === "string" ? auto.value.model_id : null
  return models.value.find((entry) => id ? entry.id === id : path === entry.id || path.endsWith(`/${entry.id}`))?.name
    ?? id
})
const realAccount = computed(() => connected.value && status.value?.trading_mode === "real")
const busy = ref(false)
const error = ref("")
const confirm = ref<"connect" | "auto" | null>(null)
const news = ref(false)
const prefs = shallowRef<Awaited<ReturnType<typeof api.platformPrefs>> | null>(null)
const dryRun = ref(true)
const allocation = ref<"topk" | "z_sigma" | "finrlx">("z_sigma")
const topk = ref(4)
const rebalance = ref(54)
const meta = ref(true)
const leverage = ref<"auto" | number>("auto")
const canSendOrders = computed(() => !realAccount.value || Boolean(autoModel.value?.capabilities.real_auto))
const tradeTickers = computed(() => {
  const saved = prefs.value?.trade_tickers
  return Array.isArray(saved) ? saved : selected.value?.tickers ?? []
})
const hasTradeTickers = computed(() => tradeTickers.value.length >= 2)
const canStart = computed(() =>
  connected.value && Boolean(autoModel.value) && hasTradeTickers.value && (dryRun.value || canSendOrders.value),
)

let disposed = false
let refreshBusy = false
let refreshRevision = 0
let poll: number | undefined
const previewBusy = ref(false)
const previewError = ref("")
const previewReady = ref(false)
const previewRows = shallowRef<Array<Record<string, unknown>>>([])
let previewRevision = 0
const previewColumns = [
  { key: "ticker", label: "Тикер" },
  { key: "side", label: "Позиция" },
  { key: "weight", label: "Целевой вес", align: "right" as const },
  { key: "lots", label: "Изменение, лоты", align: "right" as const },
]
const formattedPreview = computed(() => previewRows.value.map((row) => {
  const weight = toNum(row.weight) ?? 0
  return {
    ticker: String(row.ticker || "—"),
    side: weight > 0 ? "Лонг" : weight < 0 ? "Шорт" : "Вне позиции",
    weight: `${(weight * 100).toFixed(1)}%`,
    lots: num(toNum(row.delta_lots), 0),
  }
}))

const autoSettings = computed(() => ({
  model_id: autoModel.value?.id,
  tickers: tradeTickers.value,
  ...(alphaAuto.value ? {
    signal: "alpha",
    weight_mode: allocation.value,
    topk: Math.round(Math.max(1, Math.min(15, Number(topk.value) || 4))),
    use_meta_size: meta.value,
    rebalance_every: Math.round(Math.max(1, Math.min(200, Number(rebalance.value) || 54))),
    auto_leverage: leverage.value === "auto",
    leverage: leverage.value === "auto" ? undefined : leverage.value,
  } : {}),
}))

async function loadCatalog() {
  catalogLoading.value = true
  catalogError.value = ""
  models.value = []
  try {
    const entries = await api.listModelCatalog()
    if (!disposed) models.value = entries
  } catch (e) {
    if (!disposed) catalogError.value = e instanceof Error ? e.message : String(e)
  } finally {
    if (!disposed) catalogLoading.value = false
  }
}

async function loadPrefs() {
  try {
    const state = await api.platformPrefs()
    if (!disposed) prefs.value = state
  } catch {
    // When preferences are unavailable, use the model's training universe.
  }
}

async function refresh(force = false) {
  if (disposed || (refreshBusy && !force)) return
  const revision = ++refreshRevision
  refreshBusy = true
  try {
    const results = await Promise.allSettled([api.liveStatus(), api.autoLiveStatus()])
    if (disposed || refreshRevision !== revision) return
    if (results[0].status === "fulfilled") {
      status.value = results[0].value
      if (status.value.trading_mode === "real" || status.value.trading_mode === "virtual") {
        account.value = status.value.trading_mode
      }
    } else {
      status.value = null
    }
    if (results[1].status === "fulfilled") auto.value = results[1].value
    if (autoRunning.value && typeof auto.value?.auto_dry_run === "boolean") {
      dryRun.value = auto.value.auto_dry_run
    }
  } finally {
    if (refreshRevision === revision) refreshBusy = false
  }
}

function chooseMode(mode: "manual" | "auto") {
  void router.replace({ query: { ...route.query, mode } })
}

function rememberModel(id: string) {
  savedModel.value = id
  try {
    if (id) window.localStorage.setItem(savedModelKey, id)
    else window.localStorage.removeItem(savedModelKey)
  } catch {
    // The current selection persists for this view without storage.
  }
}

function chooseModel(id: string) {
  if (autoRunning.value || busy.value) return
  rememberModel(id)
  void router.replace({ query: { ...route.query, model: id || undefined } })
}

async function action(run: () => Promise<unknown>) {
  if (busy.value) return
  busy.value = true
  error.value = ""
  try {
    await run()
    await refresh(true)
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = false
  }
}

function connect(confirmed = false) {
  if (account.value === "real" && !confirmed) {
    confirm.value = "connect"
    return
  }
  const mode = account.value
  void action(async () => {
    status.value = await api.liveConnect({
      trading_mode: mode,
      watch_tickers: prefs.value?.watch_tickers,
      virtual_cash: mode === "virtual" ? prefs.value?.virtual_cash : undefined,
    })
  })
}

function disconnect() {
  void action(async () => {
    if (autoRunning.value) await api.autoLiveStop()
    await api.liveDisconnect()
    status.value = null
    auto.value = null
  })
}

function changeAuto(confirmed = false) {
  if (autoRunning.value) {
    void action(async () => { auto.value = await api.autoLiveStop() })
    return
  }
  if (!canStart.value) return
  if (!dryRun.value && !confirmed) {
    confirm.value = "auto"
    return
  }
  void action(async () => {
    auto.value = await api.autoLiveStart({
      ...autoSettings.value,
      dry_run: dryRun.value,
      allow_real: !dryRun.value && realAccount.value && canSendOrders.value,
    })
  })
}

function confirmAction() {
  const current = confirm.value
  confirm.value = null
  if (current === "connect") connect(true)
  if (current === "auto") changeAuto(true)
}

async function preview() {
  if (!connected.value || !autoModel.value || !hasTradeTickers.value || previewBusy.value) return
  const revision = ++previewRevision
  previewBusy.value = true
  previewError.value = ""
  previewRows.value = []
  previewReady.value = false
  try {
    const result = await api.autoLivePropose(autoSettings.value)
    if (!disposed && revision === previewRevision) {
      previewRows.value = result.targets ?? []
      previewReady.value = true
    }
  } catch (e) {
    if (!disposed && revision === previewRevision) previewError.value = e instanceof Error ? e.message : String(e)
  } finally {
    if (revision === previewRevision) previewBusy.value = false
  }
}

watch([explicitModel, selected], ([isExplicit, entry]) => {
  if (isExplicit && entry) rememberModel(entry.id)
})

watch(autoSettings, () => {
  ++previewRevision
  previewBusy.value = false
  previewError.value = ""
  previewReady.value = false
  previewRows.value = []
})
watch([requestedModel, workMode], () => {
  confirm.value = null
  if (!autoRunning.value) dryRun.value = true
})
watch(canSendOrders, (allowed) => {
  if (!allowed && !autoRunning.value) dryRun.value = true
})
watch(allocation, (value) => {
  topk.value = value === "z_sigma" ? 4 : 3
  meta.value = value !== "topk"
})

function prefsUpdated() {
  void loadPrefs()
}

onMounted(() => {
  void Promise.all([loadCatalog(), loadPrefs(), refresh()])
  poll = window.setInterval(() => void refresh(), 4000)
  window.addEventListener("traider-prefs-updated", prefsUpdated)
})
onBeforeUnmount(() => {
  disposed = true
  if (poll != null) window.clearInterval(poll)
  window.removeEventListener("traider-prefs-updated", prefsUpdated)
})
</script>

<template>
  <main class="flex min-h-0 flex-1 flex-col gap-3" data-testid="trade-view">
    <header class="flex flex-wrap items-center justify-between gap-2">
      <div>
        <h1 class="text-lg font-semibold">Торговля</h1>
        <p class="text-xs text-muted-foreground">{{ connected ? (realAccount ? 'Реальный счёт БКС' : 'Виртуальный счёт') : 'Счёт отключён' }}</p>
      </div>
      <div class="flex flex-wrap items-center gap-2">
        <Badge v-if="autoRunning" variant="success">{{ runningModel ? `Авто · ${runningModel}` : 'Авто запущено' }}</Badge>
        <Button v-if="connected" size="sm" variant="outline" :disabled="busy" @click="disconnect">Отключить</Button>
      </div>
    </header>

    <nav class="flex gap-1 rounded-lg border border-border p-1 sm:w-fit" aria-label="Режим торговли">
      <Button
        v-for="tab in ([['manual', 'Терминал'], ['auto', 'Авто']] as const)"
        :key="tab[0]"
        :variant="workMode === tab[0] ? 'secondary' : 'ghost'"
        :aria-current="workMode === tab[0] ? 'page' : undefined"
        :data-testid="`trade-tab-${tab[0]}`"
        class="flex-1 sm:min-w-24"
        @click="chooseMode(tab[0])"
      >{{ tab[1] }}</Button>
    </nav>

    <TradeModelPicker
      :model-id="requestedModel"
      :models="models"
      :loading="catalogLoading"
      :disabled="busy || autoRunning"
      @select="chooseModel"
    />
    <div v-if="catalogError" class="flex flex-wrap items-center gap-2 text-sm text-destructive" role="alert">
      <span>{{ catalogError }}</span>
      <Button size="sm" variant="outline" @click="loadCatalog">Повторить</Button>
    </div>
    <p v-else-if="staleSelection" class="text-sm text-destructive" role="alert" data-testid="trade-model-stale">
      {{ explicitModel ? 'Модель из ссылки недоступна.' : 'Сохранённая модель недоступна.' }} Выберите модель из каталога.
    </p>
    <p v-if="error" class="text-sm text-destructive" role="alert">{{ error }}</p>

    <section v-if="!connected" class="flex flex-wrap items-end gap-2 rounded-lg border border-border p-3" data-testid="trade-phase-account">
      <div class="grid min-w-48 flex-1 gap-1 text-xs">
        <label for="trade-account" class="font-medium">Счёт</label>
        <select id="trade-account" v-model="account" class="h-9 rounded border border-border bg-background px-2 text-sm">
          <option value="virtual">Виртуальный</option>
          <option value="real">Реальный БКС</option>
        </select>
      </div>
      <Button :disabled="busy" data-testid="trade-connect" @click="connect()">Подключить</Button>
    </section>

    <template v-if="workMode === 'manual'">
      <TradeSignalSnapshot v-if="noteSignal" :key="noteSignal.id" :model-id="noteSignal.id" :tickers="noteSignal.tickers" />
      <div v-if="connected" class="flex min-h-0 flex-1 flex-col gap-2">
        <Button size="sm" variant="ghost" class="self-end" :aria-pressed="news" @click="news = !news">
          {{ news ? 'Закрыть новости' : 'Новости' }}
        </Button>
        <LiveTerminal
          class="min-h-[640px] flex-1"
          embedded
          :algo="news ? 'llm' : alphaSignal ? 'model' : 'manual'"
          :catalog-model="alphaSignal"
        />
      </div>
    </template>

    <section v-else class="grid gap-3" aria-label="Автоторговля">
      <div v-if="autoRunning || autoModel" class="grid gap-2 rounded-lg border border-border p-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">Автоторговля</h2>
          <Button
            v-if="autoRunning || connected"
            :disabled="busy || (!autoRunning && !canStart)"
            :variant="autoRunning ? 'destructive' : 'default'"
            data-testid="trade-auto-toggle"
            @click="changeAuto()"
          >{{ autoRunning ? 'Остановить авто' : 'Запустить авто' }}</Button>
        </div>
        <label v-if="autoModel" class="flex items-center gap-2 text-sm">
          <input v-model="dryRun" type="checkbox" class="accent-primary" :disabled="autoRunning || busy || !canSendOrders" data-testid="trade-dry-run" />
          Режим проверки без заявок
        </label>
        <p v-if="realAccount && !canSendOrders" class="text-xs text-muted-foreground">Для этой модели на реальном счёте доступна проверка без заявок.</p>
        <p v-if="autoModel && !hasTradeTickers" class="text-xs text-muted-foreground">
          Выберите не менее двух торговых бумаг.
          <RouterLink to="/universe" class="text-primary hover:underline">Открыть список</RouterLink>
        </p>
      </div>
      <p v-else-if="selected" class="text-sm text-muted-foreground" data-testid="trade-auto-unavailable">
        Для этой модели авто недоступно.
      </p>
      <p v-else-if="!catalogLoading && !staleSelection" class="text-sm text-muted-foreground">
        Выберите модель, доступную для автоторговли.
      </p>

      <p v-if="autoRunning && auto?.last_error" role="alert" class="text-xs text-destructive">{{ auto.last_error }}</p>
      <AlphaTradeOptions
        v-if="alphaAuto"
        v-model:allocation="allocation"
        v-model:topk="topk"
        v-model:rebalance="rebalance"
        v-model:meta="meta"
        v-model:leverage="leverage"
        :disabled="busy || autoRunning"
      />
      <details v-if="autoModel && connected" class="space-y-2 rounded-lg border border-border px-3 py-2" data-testid="trade-picks">
        <summary class="cursor-pointer text-sm font-medium">Целевой портфель</summary>
        <Button size="sm" variant="outline" :disabled="previewBusy || !hasTradeTickers" data-testid="trade-picks-refresh" @click="preview">
          {{ previewBusy ? 'Рассчитываем…' : 'Рассчитать веса' }}
        </Button>
        <p v-if="previewError" role="alert" class="text-xs text-destructive">{{ previewError }}</p>
        <DataTable v-if="formattedPreview.length" :columns="previewColumns" :rows="formattedPreview" />
        <p v-else-if="previewReady" class="text-xs text-muted-foreground">Модель не предложила позиций.</p>
      </details>
      <AlphaTradeSimulation
        v-if="alphaAuto"
        :key="autoModel?.id"
        :settings="{ ...autoSettings, cash: toNum(status?.equity) ?? 1_000_000 }"
        :disabled="!hasTradeTickers"
      />
    </section>

    <ConfirmBar
      :open="confirm != null"
      :title="confirm === 'connect' ? 'Подключить реальный счёт БКС?' : 'Запустить авто с заявками?'"
      :confirm-label="confirm === 'connect' ? 'Подключить' : 'Запустить'"
      @confirm="confirmAction"
      @cancel="confirm = null"
    />
  </main>
</template>
