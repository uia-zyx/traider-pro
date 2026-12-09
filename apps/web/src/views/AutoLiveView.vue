<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, shallowRef, watch } from "vue"
import { RouterLink } from "vue-router"
import { Bot, Link2, Link2Off, Play, RefreshCw, ShieldAlert, Square } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Badge from "@/components/ui/Badge.vue"
import Input from "@/components/ui/Input.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import DataTable from "@/components/desk/DataTable.vue"
import Select from "@/components/ui/Select.vue"
import ConfirmBar from "@/components/desk/ConfirmBar.vue"
import { api, type ModelInfo } from "@/lib/api"

const models = shallowRef<ModelInfo[]>([])
const modelId = ref("")
const signalId = ref("alpha")
const signalOptions = shallowRef<Array<{ value: string; label: string }>>([
  { value: "note_torch", label: "Умная модель" },
  { value: "alpha", label: "Классическая" },
])
const isFrontier = computed(() => false)
const live = shallowRef<Record<string, unknown> | null>(null)
const portfolio = shallowRef<Record<string, unknown> | null>(null)
const proposal = shallowRef<Record<string, unknown> | null>(null)
const execResult = shallowRef<Record<string, unknown> | null>(null)
const error = ref("")
const message = ref("")
const busy = ref(false)
const dryRun = ref(true)
const mode = ref<"virtual" | "real">("virtual")
const virtualCash = ref(1_000_000)
const selectedTickers = ref<string[]>([])
const prefsTickers = ref<string[]>([])
const lookback = ref(400)
const autoRunning = ref(false)
const autoInterval = ref(60)
const autoCycle = ref(0)
const autoError = ref("")
const confirmAction = ref<"connect" | "execute" | "auto-start" | "auto-once" | null>(null)
let pollTimer: number | undefined

function num(v: unknown): number | null {
  const x = Number(v)
  return Number.isFinite(x) ? x : null
}

const modelOptions = computed(() =>
  models.value.map((m) => ({
    value: m.id,
    label: `${m.name || m.id}${m.tickers?.length ? ` · ${m.tickers.length} тик.` : ""}`,
  })),
)
const currentModel = computed(() => models.value.find((m) => m.id === modelId.value))
const connected = computed(() => Boolean(live.value?.connected))
const tradingMode = computed(() => String(live.value?.trading_mode || "offline"))
const tokenOk = computed(() => Boolean(live.value?.token_configured))

const effectiveMode = computed<"offline" | "virtual" | "real">(() => {
  const tm = tradingMode.value
  if (tm === "virtual" || tm === "real") return tm
  return connected.value ? mode.value : "offline"
})
const sessionCash = computed(() => {
  const p = portfolio.value
  if (p) {
    const v = num(p.cash_free_rub ?? p.cash ?? p.buying_power ?? p.cash_rub)
    if (v != null) return v
  }
  return num(live.value?.cash)
})
const sessionEquity = computed(() => {
  const p = portfolio.value
  if (p) {
    const v = num(p.equity_rub ?? p.equity)
    if (v != null) return v
  }
  return num(live.value?.equity)
})
const displayCash = computed(() => {
  // в подключённой сессии — только кэш BCS/virtual portfolio, не дефолт 1M
  if (connected.value) return sessionCash.value
  if (mode.value === "virtual") return virtualCash.value
  return null
})
const displayEquity = computed(() => {
  if (connected.value) return sessionEquity.value ?? sessionCash.value
  if (mode.value === "virtual") return virtualCash.value
  return null
})
const modeLabelRu = computed(() =>
  effectiveMode.value === "real" ? "реальный БКС" : "виртуальный",
)
const cashHint = computed(() => {
  if (!connected.value) return mode.value === "real" ? "после подключения" : "вирт."
  return modeLabelRu.value
})

const modelTickers = computed(() => {
  const t = currentModel.value?.tickers
  return Array.isArray(t) ? t.map((x) => String(x).toUpperCase()) : []
})

const activeTickers = computed(() => selectedTickers.value)

const chipTickers = computed(() => {
  const set = new Set<string>([...prefsTickers.value, ...modelTickers.value, ...selectedTickers.value])
  return [...set].sort()
})

function toggleTicker(t: string) {
  const u = t.toUpperCase()
  selectedTickers.value = selectedTickers.value.includes(u)
    ? selectedTickers.value.filter((x) => x !== u)
    : [...selectedTickers.value, u]
}

async function loadPrefsTickers() {
  try {
    const p = await api.platformPrefs()
    const trade = (p.trade_tickers || []).map((x) => String(x).toUpperCase()).filter(Boolean)
    const watch = (p.watch_tickers || []).map((x) => String(x).toUpperCase()).filter(Boolean)
    prefsTickers.value = trade.length ? trade : watch
    if (!selectedTickers.value.length && prefsTickers.value.length) {
      selectedTickers.value = [...prefsTickers.value]
    }
    if (p.virtual_cash != null && Number.isFinite(Number(p.virtual_cash))) {
      virtualCash.value = Number(p.virtual_cash)
    }
    if (p.default_signal && signalOptions.value.some((o) => o.value === p.default_signal)) {
      signalId.value = String(p.default_signal)
    }
  } catch {
    /* keep defaults */
  }
}

const orders = computed(
  () => (proposal.value?.orders as Array<Record<string, unknown>>) || [],
)
const targets = computed(
  () => (proposal.value?.targets as Array<Record<string, unknown>>) || [],
)

const tickerCols = [
  { key: "ticker", label: "Тикер" },
  { key: "score", label: "Score", align: "right" as const },
  { key: "weight", label: "Вес", align: "right" as const },
  { key: "price", label: "Цена", align: "right" as const },
  { key: "lot", label: "Лот шт", align: "right" as const },
  { key: "lot_cost", label: "₽/лот", align: "right" as const },
  { key: "delta_lots", label: "Δ лот", align: "right" as const },
  { key: "status", label: "Статус" },
]

const orderCols = [
  { key: "ticker", label: "Тикер" },
  { key: "side", label: "Сторона" },
  { key: "quantity", label: "Лоты", align: "right" as const },
  { key: "shares", label: "Шт", align: "right" as const },
  { key: "est_cost", label: "≈ ₽", align: "right" as const },
  { key: "score", label: "Score", align: "right" as const },
]

const tickerRows = computed(() => {
  const byT = new Map(targets.value.map((t) => [String(t.ticker).toUpperCase(), t]))
  const list = activeTickers.value.length
    ? activeTickers.value
    : modelTickers.value.length
      ? modelTickers.value
      : targets.value.map((t) => String(t.ticker).toUpperCase())
  const rows = list.map((ticker) => {
    const t = byT.get(ticker)
    return {
      ticker,
      score: t ? Number(t.score ?? 0) : null,
      weight: t ? Number(t.weight ?? 0) : null,
      price: t ? Number(t.price ?? 0) : null,
      lot: t ? Number(t.lot ?? 1) : null,
      lot_cost: t ? Number(t.lot_cost ?? 0) : null,
      delta_lots: t ? Number(t.delta_lots ?? 0) : null,
      status: t
        ? t.skipped
          ? String(t.skipped)
          : t.error
            ? String(t.error)
            : Number(t.delta_lots) !== 0
              ? "сигнал"
              : "hold"
        : "в модели",
    }
  })
  return rows.sort((a, b) => {
    const aw = Math.abs(Number(a.weight ?? 0))
    const bw = Math.abs(Number(b.weight ?? 0))
    if (bw !== aw) return bw - aw
    return Number(b.score ?? -1) - Number(a.score ?? -1)
  })
})

const orderRows = computed(() =>
  orders.value.map((o) => ({
    ticker: String(o.ticker || "—"),
    side: String(o.side || "—"),
    quantity: Number(o.quantity ?? 0),
    shares: Number(o.shares ?? 0),
    est_cost: Number(o.est_cost ?? 0),
    score: Number(o.score ?? 0),
  })),
)

const execCols = [
  { key: "ticker", label: "Тикер" },
  { key: "side", label: "Сторона" },
  { key: "quantity", label: "Лоты", align: "right" as const },
  { key: "status", label: "Статус" },
  { key: "detail", label: "Детали" },
]

const execRows = computed(() => {
  const ex = execResult.value
  if (!ex) return []
  const list = (ex.executed as Array<Record<string, unknown>> | undefined) || []
  return list.map((o) => ({
    ticker: String(o.ticker || "—"),
    side: String(o.side || "—"),
    quantity: Number(o.quantity ?? 0),
    status: String(o.status || (ex.dry_run ? "dry_run" : "ok")),
    detail: o.error
      ? String(o.error)
      : o.result
        ? "брокер ok"
        : ex.dry_run
          ? "симуляция"
          : "—",
  }))
})
const execErrorRows = computed(() => {
  const errs = (execResult.value?.errors as Array<Record<string, unknown>> | undefined) || []
  return errs.map((e) => ({
    ticker: String(e.ticker || "—"),
    side: "—",
    quantity: 0,
    status: "error",
    detail: String(e.error || "—"),
  }))
})
const execTableRows = computed(() => [...execRows.value, ...execErrorRows.value])
const execMeta = computed(() => {
  const ex = execResult.value
  if (!ex) return null
  return {
    dry_run: Boolean(ex.dry_run),
    ok: Boolean(ex.ok),
    n: Number(ex.n ?? execRows.value.length),
    mode: String(ex.trading_mode || tradingMode.value),
    detail: ex.detail != null ? String(ex.detail) : "",
  }
})

function fmt(n: unknown, d = 2) {
  const x = Number(n)
  if (!Number.isFinite(x)) return "—"
  return x.toLocaleString("ru-RU", { maximumFractionDigits: d })
}
function fmtMoney(n: unknown) {
  const x = Number(n)
  if (!Number.isFinite(x)) return "—"
  return `${x.toLocaleString("ru-RU", { maximumFractionDigits: 2 })} ₽`
}
function pct(n: unknown) {
  const x = Number(n)
  if (!Number.isFinite(x)) return "—"
  return `${(x * 100).toFixed(1)}%`
}

function syncTickersFromModel() {
  const t = modelTickers.value
  if (t.length) selectedTickers.value = [...t]
}

function syncTickersFromPrefs() {
  if (prefsTickers.value.length) selectedTickers.value = [...prefsTickers.value]
}

watch(modelId, () => {
  if (!selectedTickers.value.length) syncTickersFromModel()
  proposal.value = null
  execResult.value = null
})

function applyStatusPortfolio(st: Record<string, unknown> | null) {
  if (!st?.connected) {
    portfolio.value = null
    return
  }
  const pf = st.portfolio
  if (pf && typeof pf === "object") {
    portfolio.value = pf as Record<string, unknown>
    return
  }
  // fallback: плоские cash/equity из status
  if (st.cash != null || st.equity != null) {
    portfolio.value = {
      ...(portfolio.value || {}),
      cash_free_rub: st.cash,
      cash: st.cash,
      equity_rub: st.equity,
      equity: st.equity,
    }
  }
}

async function refreshPortfolio() {
  if (!connected.value && !live.value?.connected) {
    portfolio.value = null
    return
  }
  try {
    const p = await api.livePortfolio()
    portfolio.value = p
    const cash = num(p.cash_free_rub ?? p.cash ?? p.buying_power)
    const eq = num(p.equity_rub ?? p.equity)
    // virtualCash синхронизируем только в virtual
    if (String(live.value?.trading_mode || mode.value) === "virtual" && cash != null) {
      virtualCash.value = cash
    }
    if (proposal.value && (cash != null || eq != null)) {
      proposal.value = {
        ...proposal.value,
        cash: cash ?? proposal.value.cash,
        equity: eq ?? proposal.value.equity,
        cash_source: `session:${String(live.value?.trading_mode || mode.value)}`,
      }
    }
  } catch {
    // оставляем portfolio из status, если уже есть
  }
}

async function refreshLive() {
  try {
    live.value = await api.liveStatus()
    if (live.value?.trading_mode === "virtual" || live.value?.trading_mode === "real") {
      mode.value = live.value.trading_mode as "virtual" | "real"
    }
    applyStatusPortfolio(live.value)
    if (live.value?.connected) await refreshPortfolio()
    else portfolio.value = null
  } catch {
    live.value = null
    portfolio.value = null
  }
}

function stopPoll() {
  if (pollTimer != null) {
    window.clearInterval(pollTimer)
    pollTimer = undefined
  }
}

function startPoll() {
  stopPoll()
  // UI только читает статус; цикл живёт на API до Стоп
  pollTimer = window.setInterval(() => {
    void refreshAuto()
    if (connected.value) void refreshPortfolio()
  }, 2500)
}

async function refreshAuto() {
  try {
    const st = await api.autoLiveStatus()
    autoRunning.value = Boolean(st.running)
    autoCycle.value = Number(st.cycle ?? 0)
    autoError.value = st.last_error ? String(st.last_error) : ""
    if (typeof st.auto_interval_sec === "number" && st.auto_interval_sec > 0) {
      autoInterval.value = Number(st.auto_interval_sec)
    }
    if (typeof st.auto_dry_run === "boolean") dryRun.value = Boolean(st.auto_dry_run)
    if (st.proposal && typeof st.proposal === "object") {
      const prev = st.proposal as Record<string, unknown>
      if (connected.value && sessionCash.value != null) {
        proposal.value = {
          ...prev,
          cash: sessionCash.value,
          equity: sessionEquity.value ?? prev.equity,
          cash_source: `session:${tradingMode.value}`,
        }
      } else {
        proposal.value = prev
      }
    }
    if (st.last_execute && typeof st.last_execute === "object") {
      execResult.value = st.last_execute as Record<string, unknown>
    }
    if (Array.isArray(st.tickers) && st.tickers.length && !selectedTickers.value.length) {
      selectedTickers.value = (st.tickers as string[]).map((x) => String(x).toUpperCase())
    }
    if (st.model_path && !modelId.value) {
      const path = String(st.model_path)
      const match = models.value.find((m) => m.path === path || path.endsWith(m.id))
      if (match) modelId.value = match.id
    }
    if (autoRunning.value) startPoll()
    else stopPoll()
  } catch {
    /* API ещё без /auto — игнор */
  }
}

async function loadModels() {
  models.value = await api.listModels()
  if (!modelId.value && models.value[0]) {
    modelId.value = models.value[0].id
    syncTickersFromModel()
  }
  try {
    const sig = await api.tradeSignals()
    if (Array.isArray(sig.signals) && sig.signals.length) {
      signalOptions.value = sig.signals.map((s) => ({
        value: s.id,
        label: s.label || s.id,
      }))
      if (sig.default && !signalOptions.value.some((o) => o.value === signalId.value)) {
        signalId.value = String(sig.default)
      }
    }
  } catch {
    /* keep defaults */
  }
}

async function doConnect() {
  error.value = ""
  message.value = ""
  if (mode.value === "real" && confirmAction.value !== "connect") {
    confirmAction.value = "connect"
    return
  }
  confirmAction.value = null
  busy.value = true
  try {
    const watch = activeTickers.value.slice(0, 20)
    proposal.value = null
    execResult.value = null
    live.value = await api.liveConnect({
      trading_mode: mode.value,
      virtual_cash: mode.value === "virtual" ? virtualCash.value : undefined,
      watch_tickers: watch.length ? watch : undefined,
    })
    applyStatusPortfolio(live.value)
    await refreshPortfolio()
    const cashLabel = fmtMoney(sessionCash.value)
    message.value =
      mode.value === "real"
        ? `Реальный БКС · кэш ${cashLabel}`
        : `Виртуальный счёт · кэш ${cashLabel}`
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = false
  }
}

async function doDisconnect() {
  error.value = ""
  busy.value = true
  try {
    if (autoRunning.value) {
      try {
        await api.autoLiveStop()
      } catch {
        /* ignore */
      }
      autoRunning.value = false
      stopPoll()
    }
    await api.liveDisconnect()
    portfolio.value = null
    proposal.value = null
    await refreshLive()
    message.value = "Отключено"
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = false
  }
}

watch(mode, (next, prev) => {
  if (next === prev || connected.value) return
  // офлайн-переключение: не показываем вирт. 1M как «кэш BCS»
  if (next === "real") {
    portfolio.value = null
    if (proposal.value) {
      proposal.value = { ...proposal.value, cash: undefined, equity: undefined }
    }
  }
})

async function runPropose() {
  error.value = ""
  message.value = ""
  if (!isFrontier.value && !modelId.value) {
    error.value = "Выберите модель"
    return
  }
  if (activeTickers.value.length < 2) {
    error.value = "Нужно ≥2 тикера"
    return
  }
  busy.value = true
  execResult.value = null
  try {
    const m = currentModel.value
    if (connected.value) await refreshPortfolio()
    const res = await api.autoLivePropose({
      model: isFrontier.value ? undefined : m?.path || m?.id || modelId.value,
      tickers: activeTickers.value,
      lookback_days: lookback.value,
      signal: signalId.value,
      // при сессии кэш только из BCS/virtual portfolio
      cash: connected.value ? undefined : virtualCash.value,
    })
    proposal.value = res
    if (connected.value) await refreshPortfolio()
    message.value = `Готово: ${res.n_orders ?? 0} ордеров · кэш ${fmtMoney(res.cash)} · ${String(res.cash_source || "")}`
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e)
    error.value =
      /not found/i.test(msg)
        ? "API без /live/auto — перезапустите контейнер api и обновите страницу"
        : msg
  } finally {
    busy.value = false
  }
}

async function runExecute() {
  error.value = ""
  message.value = ""
  if (!orders.value.length) {
    error.value = "Сначала рассчитайте сигнал"
    return
  }
  if (!connected.value) {
    error.value = "Подключите BCS на этой вкладке"
    return
  }
  if (tradingMode.value === "real" && !dryRun.value && confirmAction.value !== "execute") {
    confirmAction.value = "execute"
    return
  }
  confirmAction.value = null
  busy.value = true
  try {
    const res = await api.autoLiveExecute({
      dry_run: dryRun.value,
      allow_real: tradingMode.value === "real" && !dryRun.value,
      orders: orders.value,
    })
    execResult.value = res
    message.value = dryRun.value
      ? `Dry-run: ${Number(res.n) || 0} ордеров`
      : `Исполнено: ${Number(res.n) || 0}`
    await refreshLive()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = false
  }
}

function autoBody() {
  const m = currentModel.value
  return {
    model: isFrontier.value ? undefined : m?.path || m?.id || modelId.value,
    tickers: activeTickers.value,
    lookback_days: lookback.value,
    interval_sec: autoInterval.value,
    dry_run: dryRun.value,
    allow_real: tradingMode.value === "real" && !dryRun.value,
    signal: signalId.value,
  }
}

async function startAuto() {
  error.value = ""
  message.value = ""
  if (!connected.value) {
    error.value = "Сначала подключите BCS"
    return
  }
  if ((!isFrontier.value && !modelId.value) || activeTickers.value.length < 2) {
    error.value = "Нужны сигнал/модель и ≥2 тикера"
    return
  }
  if (tradingMode.value === "real" && !dryRun.value && confirmAction.value !== "auto-start") {
    confirmAction.value = "auto-start"
    return
  }
  confirmAction.value = null
  busy.value = true
  try {
    const st = await api.autoLiveStart(autoBody())
    autoRunning.value = Boolean(st.running)
    autoCycle.value = Number(st.cycle ?? 0)
    message.value = dryRun.value
      ? `Авто ∞ · dry-run каждые ${autoInterval.value}с · до Стоп`
      : `Авто ∞ · REAL каждые ${autoInterval.value}с · до Стоп`
    startPoll()
    await refreshAuto()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = false
  }
}

async function stopAuto() {
  busy.value = true
  try {
    await api.autoLiveStop()
    autoRunning.value = false
    stopPoll()
    message.value = "Авто остановлен"
    await refreshAuto()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = false
  }
}

async function runOnceAuto() {
  error.value = ""
  if (!connected.value) {
    error.value = "Сначала подключите BCS"
    return
  }
  if (tradingMode.value === "real" && !dryRun.value && confirmAction.value !== "auto-once") {
    confirmAction.value = "auto-once"
    return
  }
  confirmAction.value = null
  busy.value = true
  try {
    const res = await api.autoLiveRunOnce(autoBody())
    if (res.proposal && typeof res.proposal === "object") {
      proposal.value = res.proposal as Record<string, unknown>
    }
    if (res.execute && typeof res.execute === "object") {
      execResult.value = res.execute as Record<string, unknown>
    }
    message.value = `Цикл #${res.cycle ?? "—"} · ${(res.execute as Record<string, unknown> | undefined)?.n ?? 0} ордеров`
    await refreshLive()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = false
  }
}

function onConfirmBar() {
  const a = confirmAction.value
  if (a === "connect") void doConnect()
  else if (a === "execute") void runExecute()
  else if (a === "auto-start") void startAuto()
  else if (a === "auto-once") void runOnceAuto()
}

onMounted(async () => {
  try {
    await Promise.all([loadModels(), refreshLive(), loadPrefsTickers()])
    await refreshAuto()
    if (!selectedTickers.value.length) {
      if (prefsTickers.value.length) syncTickersFromPrefs()
      else syncTickersFromModel()
    }
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  }
})

onUnmounted(() => {
  stopPoll()
})
</script>

<template>
  <div class="mx-auto flex w-full max-w-5xl flex-col gap-2">
    <!-- Session + model -->
    <Panel body-class="!p-2.5 space-y-2.5">
      <div class="flex flex-wrap items-center gap-1.5">
        <Badge :variant="connected ? 'success' : 'outline'">
          {{ connected ? modeLabelRu : 'офлайн' }}
        </Badge>
        <Badge variant="outline">{{ activeTickers.length }} бумаг</Badge>
        <Badge v-if="autoRunning" variant="success">авто · {{ autoCycle }}</Badge>
        <Badge v-else-if="autoError" variant="warn">ошибка авто</Badge>
      </div>

      <div class="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
        <label class="text-[10px] uppercase text-muted-foreground">
          Режим
          <select
            v-model="mode"
            class="mt-1 flex h-8 w-full rounded-md border border-input bg-muted/30 px-2 text-sm"
            :disabled="connected"
          >
            <option value="virtual">виртуальный</option>
            <option value="real">реальный</option>
          </select>
        </label>
        <label class="text-[10px] uppercase text-muted-foreground">
          Модель
          <Select
            v-model="signalId"
            class="mt-1"
            :options="signalOptions"
            placeholder="Модель"
          />
        </label>
        <label
          v-if="!isFrontier"
          class="text-[10px] uppercase text-muted-foreground"
        >
          Checkpoint
          <Select
            v-model="modelId"
            class="mt-1"
            :options="modelOptions"
            placeholder="Нет моделей — обучите в Лаборатории"
          />
        </label>
      </div>

      <div>
        <div class="mb-1 flex flex-wrap items-center justify-between gap-2">
          <p class="text-[10px] uppercase text-muted-foreground">
            Вселенная · {{ activeTickers.length }}
          </p>
          <div class="flex gap-2 text-[11px]">
            <button
              v-if="prefsTickers.length"
              type="button"
              class="text-primary hover:underline"
              @click="syncTickersFromPrefs"
            >
              из «Акции»
            </button>
            <button
              v-if="modelTickers.length"
              type="button"
              class="text-primary hover:underline"
              @click="syncTickersFromModel"
            >
              из модели
            </button>
            <RouterLink to="/universe" class="text-muted-foreground hover:text-primary">
              изменить →
            </RouterLink>
          </div>
        </div>
        <div class="flex min-h-9 flex-wrap gap-1 rounded-md border border-border p-1.5">
          <button
            v-for="t in chipTickers.slice(0, 40)"
            :key="t"
            type="button"
            class="rounded border px-2 py-0.5 text-[11px] font-semibold"
            :class="
              activeTickers.includes(t)
                ? 'border-primary bg-primary/10 text-primary'
                : 'border-transparent text-muted-foreground hover:bg-muted/40'
            "
            @click="toggleTicker(t)"
          >
            {{ t }}
          </button>
          <span v-if="!chipTickers.length" class="px-1 text-[11px] text-muted-foreground">
            Список пуст — откройте вкладку «Акции»
          </span>
        </div>
      </div>

      <div class="flex flex-wrap items-end gap-2">
        <div class="flex flex-wrap gap-1.5">
          <Button v-if="!connected" size="sm" :disabled="busy" @click="doConnect">
            <Link2 class="h-3.5 w-3.5" /> Подключить
          </Button>
          <Button v-else variant="outline" size="sm" :disabled="autoRunning" @click="doDisconnect">
            <Link2Off class="h-3.5 w-3.5" /> Откл.
          </Button>
          <Button :disabled="busy || (!isFrontier && !modelId) || autoRunning" @click="runPropose">
            <Bot class="h-3.5 w-3.5" /> Рассчитать
          </Button>
          <Button
            variant="secondary"
            :disabled="busy || !orders.length || autoRunning"
            @click="runExecute"
          >
            <Play class="h-3.5 w-3.5" />
            {{ dryRun ? 'Только расчёт' : 'Исполнить' }}
          </Button>
          <Button
            v-if="!autoRunning"
            variant="default"
            :disabled="busy || !connected || (!isFrontier && !modelId)"
            @click="startAuto"
          >
            <Bot class="h-3.5 w-3.5" /> Авто
          </Button>
          <Button v-else variant="destructive" size="sm" :disabled="busy" @click="stopAuto">
            <Square class="h-3.5 w-3.5" /> Стоп
          </Button>
          <Button variant="ghost" size="icon" @click="refreshLive().then(refreshAuto)">
            <RefreshCw class="h-4 w-4" />
          </Button>
        </div>
        <label class="ml-auto inline-flex items-center gap-1.5 pb-1 text-[11px] text-muted-foreground">
          <input v-model="dryRun" type="checkbox" class="rounded border-border" :disabled="autoRunning" />
          без исполнения
        </label>
      </div>

      <details class="rounded-md border border-border px-2 py-1.5">
        <summary class="cursor-pointer text-[11px] text-muted-foreground">Дополнительно</summary>
        <div class="mt-2 flex flex-wrap gap-2">
          <label class="w-28 text-[10px] uppercase text-muted-foreground">
            История дн.
            <Input v-model.number="lookback" type="number" class="mt-1" :disabled="autoRunning" />
          </label>
          <label class="w-28 text-[10px] uppercase text-muted-foreground">
            Интервал с
            <Input
              v-model.number="autoInterval"
              type="number"
              class="mt-1"
              :disabled="autoRunning"
              min="15"
            />
          </label>
          <label
            v-if="mode === 'virtual' && !connected"
            class="w-36 text-[10px] uppercase text-muted-foreground"
          >
            Кэш ₽
            <Input v-model.number="virtualCash" type="number" class="mt-1" />
          </label>
        </div>
      </details>
      <p v-if="autoError" class="text-xs text-destructive">Авто: {{ autoError }}</p>
      <p v-if="error" class="text-xs text-destructive">{{ error }}</p>
      <p v-else-if="message" class="text-xs text-primary">{{ message }}</p>
    </Panel>

    <div class="grid shrink-0 grid-cols-2 gap-2 sm:grid-cols-4">
      <Panel body-class="!py-2.5">
        <Stat
          label="Капитал"
          :value="fmtMoney(displayEquity)"
          :hint="connected ? modeLabelRu : undefined"
        />
      </Panel>
      <Panel body-class="!py-2.5">
        <Stat label="Кэш" :value="fmtMoney(displayCash)" tone="buy" :hint="cashHint" />
      </Panel>
      <Panel body-class="!py-2.5">
        <Stat label="Заявок" :value="String(proposal?.n_orders ?? '—')" />
      </Panel>
      <Panel body-class="!py-2.5">
        <Stat
          label="Маржа"
          :value="String((proposal?.engine as Record<string, unknown> | undefined)?.margin_mode || '—')"
        />
      </Panel>
    </div>

    <Panel title="Акции модели · scores / веса / лоты" body-class="!p-0">
      <DataTable
        :columns="tickerCols"
        :rows="tickerRows"
        dense
        max-height="320px"
        empty="Выберите модель — тикеры подтянутся из обучения"
      >
        <template #cell-score="{ value }">{{ value == null ? '—' : fmt(value, 3) }}</template>
        <template #cell-weight="{ value }">{{ value == null ? '—' : pct(value) }}</template>
        <template #cell-price="{ value }">{{ value == null ? '—' : fmt(value, 4) }}</template>
        <template #cell-lot_cost="{ value }">{{ value == null ? '—' : fmtMoney(value) }}</template>
        <template #cell-delta_lots="{ value }">
          <span
            v-if="value != null"
            :class="Number(value) > 0 ? 'buy' : Number(value) < 0 ? 'sell' : ''"
          >
            {{ Number(value) > 0 ? '+' : '' }}{{ value }}
          </span>
          <span v-else>—</span>
        </template>
      </DataTable>
    </Panel>

    <Panel title="Ордера к исполнению" body-class="!p-0">
      <DataTable
        :columns="orderCols"
        :rows="orderRows"
        dense
        max-height="220px"
        empty="Нет дельт — рассчитайте сигнал"
      >
        <template #cell-side="{ value }">
          <span :class="String(value) === 'buy' ? 'buy' : 'sell'">{{ value }}</span>
        </template>
        <template #cell-est_cost="{ value }">{{ fmtMoney(value) }}</template>
        <template #cell-score="{ value }">{{ fmt(value, 3) }}</template>
      </DataTable>
    </Panel>

    <Panel v-if="execResult" title="Результат исполнения" body-class="!p-0">
      <div class="grid grid-cols-2 gap-px border-b border-border sm:grid-cols-4">
        <div class="px-3 py-2">
          <Stat
            label="Режим"
            :value="execMeta?.dry_run ? 'dry-run' : 'live'"
            :tone="execMeta?.dry_run ? 'muted' : 'sell'"
          />
        </div>
        <div class="px-3 py-2">
          <Stat label="Сессия" :value="execMeta?.mode || '—'" />
        </div>
        <div class="px-3 py-2">
          <Stat label="Ордеров" :value="String(execMeta?.n ?? '—')" tone="buy" />
        </div>
        <div class="px-3 py-2">
          <Stat
            label="Статус"
            :value="execMeta?.ok ? 'ok' : 'ошибки'"
            :tone="execMeta?.ok ? 'buy' : 'sell'"
          />
        </div>
      </div>
      <p v-if="execMeta?.detail" class="border-b border-border px-3 py-2 text-[11px] text-muted-foreground">
        {{ execMeta.detail }}
      </p>
      <DataTable
        :columns="execCols"
        :rows="execTableRows"
        dense
        max-height="220px"
        empty="Нет исполненных ордеров"
      >
        <template #cell-side="{ value }">
          <span :class="String(value) === 'buy' ? 'buy' : String(value) === 'sell' ? 'sell' : ''">
            {{ value }}
          </span>
        </template>
        <template #cell-status="{ value }">
          <Badge
            :variant="
              String(value) === 'ok'
                ? 'success'
                : String(value) === 'error'
                  ? 'destructive'
                  : 'outline'
            "
          >
            {{ value }}
          </Badge>
        </template>
      </DataTable>
    </Panel>

    <ConfirmBar
      :open="confirmAction != null"
      :title="
        confirmAction === 'connect'
          ? 'Включить реальный БКС?'
          : confirmAction === 'auto-start'
            ? 'Запустить авто в реальном БКС?'
            : 'Исполнить в реальном БКС?'
      "
      detail="Заявки модели уйдут брокеру. Проверьте лоты (цена × размер лота) и кэш. Dry-run безопаснее."
      :confirm-label="
        confirmAction === 'connect'
          ? 'Подключить реальный'
          : confirmAction === 'auto-start'
            ? 'Запустить авто'
            : 'Исполнить реально'
      "
      danger
      @cancel="confirmAction = null"
      @confirm="onConfirmBar"
    />

    <p class="flex items-start gap-2 text-[11px] text-muted-foreground">
      <ShieldAlert class="mt-0.5 h-3.5 w-3.5 shrink-0 text-warn" />
      Авто работает бесконечно (сигнал → лоты → исполнение), пока не нажмёте Стоп.
      Dry-run по умолчанию; real — только с подтверждением.
    </p>
  </div>
</template>
