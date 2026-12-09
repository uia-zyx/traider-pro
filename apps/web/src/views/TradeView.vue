<script setup lang="ts">
import { computed, defineAsyncComponent, onBeforeUnmount, onMounted, reactive, ref, shallowRef, watch } from "vue"
import { useRoute } from "vue-router"
import { Brain, Newspaper, RefreshCw } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Badge from "@/components/ui/Badge.vue"
import Stat from "@/components/desk/Stat.vue"
import DataTable from "@/components/desk/DataTable.vue"
import ConfirmBar from "@/components/desk/ConfirmBar.vue"
import EquityChart from "@/components/charts/EquityChart.vue"
import Input from "@/components/ui/Input.vue"
import { api } from "@/lib/api"
import { money, num, toNum } from "@/lib/format"
import { useModelsStore } from "@/stores/models"
import { useRlStore } from "@/stores/rl"

type TargetRow = {
  ticker: string
  weight: number
  score: number
  price?: number
  side: "long" | "short" | "flat"
  delta_lots?: number
  skipped?: string
  error?: string
}

const LiveTerminal = defineAsyncComponent(() => import("@/views/LiveView.vue"))

type Algo = "model" | "llm"
type Phase = "account" | "algo" | "work"
type SignalId = "alpha" | "note_torch"
type WorkMode = "desk" | "auto"
type WeightMode = "topk" | "z_sigma" | "finrlx"

type ModeDef = {
  id: string
  label: string
  weight_mode: WeightMode
  topk: number
  use_meta_size: boolean
  reb: number
  title: string
  summary: string
  how: string
}

type SignalTab = {
  id: SignalId
  label: string
  short: string
  kind: "alpha" | "policy"
  blurb: string
  modes: ModeDef[]
}

const SIGNAL_TABS: SignalTab[] = [
  {
    id: "alpha",
    label: "Своя модель",
    short: "Своя",
    kind: "alpha",
    blurb: "Загруженный checkpoint",
    modes: [
      {
        id: "paper",
        label: "Топ-3",
        title: "Топ-3 акции",
        weight_mode: "topk",
        topk: 3,
        use_meta_size: false,
        reb: 54,
        summary: "Классический paper-отбор топ-3 по α-скору.",
        how: "Нужен выбранный checkpoint в шапке. Берём 3 лучших по вероятности роста.",
      },
      {
        id: "z",
        label: "По силе",
        title: "По силе сигнала",
        weight_mode: "z_sigma",
        topk: 4,
        use_meta_size: true,
        reb: 54,
        summary: "Вес по силе α, с meta-размером.",
        how: "Подходит для моделей с калиброванным скором 0…1.",
      },
      {
        id: "finrlx",
        label: "FinRL-X",
        title: "FinRL-X · правила аллокации",
        weight_mode: "finrlx",
        topk: 3,
        use_meta_size: true,
        reb: 54,
        summary: "Веса портфеля по правилам FinRL-X и сигналам alpha.",
        how: "Выберите обученную alpha-модель. Аллокатор преобразует её оценки в веса портфеля.",
      },
    ],
  },
  {
    id: "note_torch",
    label: "Умная модель",
    short: "Умная",
    kind: "policy",
    blurb: "Диагностика сигнала по закрытым свечам",
    modes: [
      {
        id: "note",
        label: "Стандарт",
        title: "Умная модель",
        weight_mode: "topk",
        topk: 2,
        use_meta_size: false,
        reb: 54,
        summary: "Показывает снимок сигнала обученной политики.",
        how: "Для просмотра нужен checkpoint с выбранным набором бумаг.",
      },
    ],
  },
]

const route = useRoute()
const models = useModelsStore()
const rl = useRlStore()

const status = shallowRef<Record<string, unknown> | null>(null)
const portfolio = shallowRef<Record<string, unknown> | null>(null)
const positions = shallowRef<Array<Record<string, unknown>>>([])
const auto = shallowRef<Record<string, unknown> | null>(null)
const mode = ref<"virtual" | "real">("virtual")
const algo = ref<Algo | null>(null)
const dryRun = ref(true)
/** null = авто-плечо; иначе фиксированное ×N */
const leverageMode = ref<"auto" | 1 | 2 | 3 | 5 | 10 | 15 | 20 | 25>("auto")
const leverageChoices = [1, 2, 3, 5, 10, 15, 20, 25] as const
const busy = ref(false)
const error = ref("")
const message = ref("")
const confirm = ref<"connect" | "auto" | null>(null)
const workTab = ref<WorkMode>("desk")
const signalId = ref<SignalId>("alpha")
const modeBySignal = reactive<Record<SignalId, string>>({
  alpha: "z",
  note_torch: "note",
})
/** Живые параметры выбранного режима — UI подстраивается под weight_mode. */
const modeParams = reactive({
  topk: 3,
  reb: 54,
  use_meta_size: false,
})
const prefsTradeTickers = shallowRef<string[] | null>(null)
const prefsWatchTickers = shallowRef<string[] | null>(null)
const prefsVirtualCash = ref<number | null>(null)
const prefsLoaded = ref(false)
const pickBusy = ref(false)
const pickError = ref("")
const pickTargets = shallowRef<TargetRow[]>([])
const pickEquity = ref<number | null>(null)
let pickTimer: number | undefined
let picksRevision = 0
let timer: number | undefined

function isoDay(d: Date) {
  return d.toISOString().slice(0, 10)
}
const _today = new Date()
const _monthAgo = new Date(_today.getTime() - 30 * 86400_000)
const simFrom = ref(isoDay(_monthAgo))
const simTo = ref(isoDay(_today))
const simBusy = ref(false)
const simError = ref("")
const simRunId = ref("")
const simMetrics = shallowRef<Record<string, unknown> | null>(null)
const simEquity = shallowRef<{ time: number[]; equity: number[] } | null>(null)
const simTrades = shallowRef<Array<Record<string, unknown>>>([])
const simTradesTotal = ref(0)

const simTradeCols = [
  { key: "time", label: "Время" },
  { key: "ticker", label: "Тикер" },
  { key: "side", label: "Сторона" },
  { key: "qty", label: "Кол-во", align: "right" as const },
  { key: "price", label: "Цена", align: "right" as const },
  { key: "score", label: "Score", align: "right" as const },
  { key: "weight", label: "Вес", align: "right" as const },
  { key: "equity", label: "Капитал", align: "right" as const },
]

function tradeTimeLabel(value: unknown) {
  const seconds = Number(value)
  if (!Number.isFinite(seconds)) return "—"
  const date = new Date(seconds * 1000)
  return Number.isNaN(date.getTime()) ? "—" : date.toLocaleString()
}

const simTradeRows = computed(() =>
  simTrades.value.map((t) => ({
    time: tradeTimeLabel(t.time),
    ticker: String(t.ticker || "—"),
    side: String(t.side || "—"),
    qty: num(toNum(t.qty), 0),
    price: num(toNum(t.price), 2),
    score: num(toNum(t.score), 3),
    weight: num(toNum(t.weight), 2),
    equity: num(toNum(t.equity), 0),
  })),
)

const simRetLabel = computed(() => {
  const r = toNum(simMetrics.value?.ret)
  if (r == null) return "—"
  return `${(r * 100).toFixed(1)}%`
})

const currentTab = computed(() => SIGNAL_TABS.find((t) => t.id === signalId.value) || SIGNAL_TABS[0])
const currentMode = computed(() => {
  const tab = currentTab.value
  const mid = modeBySignal[tab.id]
  return tab.modes.find((m) => m.id === mid) || tab.modes[0]
})
const isNote = computed(() => currentTab.value.kind !== "alpha")
const connected = computed(() => Boolean(status.value?.connected))
const effMode = computed(() => String(status.value?.trading_mode || mode.value))
const autoRunning = computed(() => Boolean(auto.value?.running))
const equity = computed(() =>
  toNum(portfolio.value?.equity_rub ?? portfolio.value?.equity ?? status.value?.equity),
)
const cash = computed(() =>
  toNum(portfolio.value?.cash_free_rub ?? portfolio.value?.cash ?? status.value?.cash),
)
const model = computed(() => models.selected)

const phase = computed<Phase>(() => {
  if (!connected.value) return "account"
  if (!algo.value) return "algo"
  return "work"
})

const tradeTickers = computed(() => {
  if (prefsTradeTickers.value !== null) return prefsTradeTickers.value
  const t = model.value?.tickers
  if (Array.isArray(t) && t.length >= 1) return t.map((x) => String(x).toUpperCase())
  return rl.settings.tickers.length ? rl.settings.tickers : ["SBER", "GAZP", "LKOH", "GMKN", "ROSN", "NVTK", "MTSS", "MAGN", "ALRS", "MOEX"]
})
const canUseTradeTickers = computed(() => tradeTickers.value.length >= 2)
const tradeTickersError = "Выберите и сохраните не менее двух торговых бумаг в разделе «Вселенная»."

function syncModeParamsFromPreset(m: ModeDef) {
  modeParams.topk = m.topk
  modeParams.reb = m.reb
  modeParams.use_meta_size = m.use_meta_size
}

const modeIsTopk = computed(() => currentMode.value.weight_mode === "topk")
const modeIsZ = computed(() => currentMode.value.weight_mode === "z_sigma")
const modeIsFinRlx = computed(() => currentMode.value.weight_mode === "finrlx")

const longPicks = computed(() =>
  pickTargets.value
    .filter((r) => r.side === "long")
    .sort((a, b) => b.weight - a.weight || b.score - a.score),
)
const shortPicks = computed(() =>
  pickTargets.value
    .filter((r) => r.side === "short")
    .sort((a, b) => a.weight - b.weight || a.score - b.score),
)
const weightedPicks = computed(() =>
  pickTargets.value
    .filter((r) => Math.abs(r.weight) > 1e-6)
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)),
)
const maxAbsWeight = computed(() =>
  Math.max(1e-9, ...weightedPicks.value.map((r) => Math.abs(r.weight))),
)

function fmtPct(v: number) {
  return `${(v * 100).toFixed(1)}%`
}
function fmtScore(v: number) {
  return `${(v * 100).toFixed(1)}%`
}

const cols = [
  { key: "ticker", label: "Тикер" },
  { key: "qty", label: "Кол-во", align: "right" as const },
  { key: "avg", label: "Средняя", align: "right" as const },
  { key: "pnl", label: "P&L", align: "right" as const },
]
const rows = computed(() =>
  positions.value.map((p) => ({
    ticker: String(p.ticker || p.symbol || "—"),
    qty: num(toNum(p.quantity ?? p.qty ?? p.shares), 0),
    avg: num(toNum(p.avg_price ?? p.average_price ?? p.price), 2),
    pnl: num(toNum(p.unrealized_pl ?? p.pnl), 0),
  })),
)

function proposeBody() {
  const m = currentMode.value
  const autoLev = leverageMode.value === "auto"
  return {
    model: isNote.value ? undefined : model.value ? String(model.value.path || model.value.id) : undefined,
    tickers: tradeTickers.value,
    signal: signalId.value,
    weight_mode: m.weight_mode,
    topk: Math.max(1, Math.min(15, Number(modeParams.topk) || m.topk)),
    use_meta_size: Boolean(modeParams.use_meta_size),
    rebalance_every: Math.max(1, Math.min(200, Number(modeParams.reb) || m.reb)),
    auto_leverage: autoLev,
    leverage: autoLev ? undefined : Number(leverageMode.value),
  }
}

const autoLevLabel = computed(() => {
  const info = auto.value?.leverage_info as Record<string, unknown> | undefined
  const proposal = auto.value?.proposal as Record<string, unknown> | undefined
  const eng = proposal?.engine as Record<string, unknown> | undefined
  const L = toNum(info?.leverage) ?? toNum(eng?.leverage)
  if (leverageMode.value === "auto") return L != null ? `Авто ×${L}` : "Авто"
  return `×${leverageMode.value}`
})

async function loadPlatformPrefs(opts?: { applySignal?: boolean }) {
  try {
    const p = await api.platformPrefs()
    if (Array.isArray(p.trade_tickers)) {
      prefsTradeTickers.value = p.trade_tickers.map((x) => String(x).toUpperCase())
    }
    if (Array.isArray(p.watch_tickers)) {
      prefsWatchTickers.value = p.watch_tickers.map((x) => String(x).toUpperCase())
    }
    if (Number.isFinite(p.virtual_cash) && p.virtual_cash > 0) prefsVirtualCash.value = p.virtual_cash
    prefsLoaded.value = true
    // Сигнал только при старте: иначе prefs/default «Факторы» сбрасывает клик «Нейросеть»
    if (
      opts?.applySignal &&
      p.default_signal &&
      SIGNAL_TABS.some((t) => t.id === p.default_signal)
    ) {
      signalId.value = p.default_signal as SignalId
    }
  } catch {
    /* defaults */
  }
}

async function refreshPicks() {
  if (algo.value !== "model" || phase.value !== "work") return
  const revision = ++picksRevision
  const selection = tradeTickers.value
  const signal = signalId.value
  const current = () => revision === picksRevision && selection === tradeTickers.value && signal === signalId.value
  if (!canUseTradeTickers.value) {
    pickError.value = tradeTickersError
    pickTargets.value = []
    pickEquity.value = null
    return
  }
  if (!isNote.value && !model.value) {
    pickError.value = "Для «Своя» выберите checkpoint в шапке"
    pickTargets.value = []
    return
  }
  pickBusy.value = true
  pickError.value = ""
  try {
    if (isNote.value) {
      const snap = await api.autoLiveScore({ tickers: selection, signal })
      if (!current()) return
      const rows = Array.isArray(snap.rows) ? snap.rows as Array<Record<string, unknown>> : []
      pickTargets.value = rows.map((row) => ({
        ticker: String(row.ticker ?? ""),
        score: Number(row.score ?? 0),
        weight: 0,
        side: row.score === 1 ? "long" : row.score === -1 ? "short" : "flat",
        price: toNum(row.close) ?? undefined,
      }))
      pickEquity.value = null
      return
    }
    const res = await api.autoLivePropose(proposeBody())
    if (!current()) return
    const targets = Array.isArray(res.targets) ? res.targets : []
    pickTargets.value = targets.map((raw) => {
      const r = raw as Record<string, unknown>
      const w = Number(r.weight ?? 0)
      const score = Number(r.score ?? 0)
      let side: TargetRow["side"] = "flat"
      if (w > 1e-6) side = "long"
      else if (w < -1e-6) side = "short"
      return {
        ticker: String(r.ticker || "").toUpperCase(),
        weight: w,
        score,
        price: r.price != null ? Number(r.price) : undefined,
        side,
        delta_lots: r.delta_lots != null ? Number(r.delta_lots) : undefined,
        skipped: r.skipped != null ? String(r.skipped) : undefined,
        error: r.error != null ? String(r.error) : undefined,
      }
    })
    pickEquity.value = toNum(res.equity) ?? null
  } catch (e) {
    if (current()) {
      pickError.value = e instanceof Error ? e.message : String(e)
      pickTargets.value = []
    }
  } finally {
    if (revision === picksRevision) pickBusy.value = false
  }
}

function scheduleRefreshPicks() {
  if (pickTimer != null) window.clearTimeout(pickTimer)
  pickTimer = window.setTimeout(() => void refreshPicks(), 450)
}

function openTickerInTerminal(ticker: string) {
  const t = ticker.toUpperCase()
  try {
    localStorage.setItem("traider_focus_ticker", t)
  } catch {
    /* ignore */
  }
  window.dispatchEvent(new CustomEvent("traider-focus-ticker", { detail: t }))
  workTab.value = "desk"
  message.value = `Терминал · ${t}`
}

async function refresh() {
  try {
    status.value = await api.liveStatus()
    if (status.value.trading_mode === "virtual" || status.value.trading_mode === "real") {
      mode.value = status.value.trading_mode as "virtual" | "real"
    }
    if (status.value.connected) {
      const [p, pos] = await Promise.all([
        api.livePortfolio().catch(() => null),
        api.livePositions().catch(() => []),
      ])
      portfolio.value = p
      const fromPortfolio =
        p && Array.isArray(p.positions) ? (p.positions as Array<Record<string, unknown>>) : null
      positions.value = fromPortfolio ?? (Array.isArray(pos) ? (pos as Array<Record<string, unknown>>) : [])
    } else {
      portfolio.value = null
      positions.value = []
      algo.value = null
      workTab.value = "desk"
    }
  } catch {
    status.value = null
  }
  try {
    auto.value = await api.autoLiveStatus()
    if (typeof auto.value.auto_dry_run === "boolean" && auto.value.running) {
      dryRun.value = Boolean(auto.value.auto_dry_run)
    }
    // Не перетирать выбранную вкладку (Нейросеть→Факторы), пока авто не запущено
    if (
      auto.value.running && workTab.value === "auto" &&
      typeof auto.value.signal === "string" &&
      SIGNAL_TABS.some((t) => t.id === auto.value?.signal)
    ) {
      signalId.value = auto.value.signal as SignalId
    }
  } catch {
    auto.value = null
  }
}

async function guard(fn: () => Promise<void>) {
  error.value = ""
  message.value = ""
  busy.value = true
  try {
    await fn()
    await refresh()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = false
  }
}

function connect() {
  if (mode.value === "real" && confirm.value !== "connect") {
    confirm.value = "connect"
    return
  }
  confirm.value = null
  void guard(async () => {
    if (!prefsLoaded.value) await loadPlatformPrefs({ applySignal: false })
    await api.liveConnect({
      trading_mode: mode.value,
      watch_tickers: prefsWatchTickers.value ?? undefined,
      virtual_cash: mode.value === "virtual" ? prefsVirtualCash.value ?? undefined : undefined,
    })
  })
}

function disconnect() {
  void guard(async () => {
    if (autoRunning.value) await api.autoLiveStop().catch(() => undefined)
    await api.liveDisconnect()
  })
}

function pickAlgo(next: Algo) {
  algo.value = next
  workTab.value = "desk"
  message.value =
    next === "model"
      ? `${currentTab.value.label} · ${currentMode.value.label}`
      : "Новости и оценка BUY/HOLD/SELL"
}

function pickSignal(id: SignalId) {
  signalId.value = id
  const tab = SIGNAL_TABS.find((t) => t.id === id)
  const modeId = modeBySignal[id]
  const mode = tab?.modes.find((m) => m.id === modeId) || tab?.modes[0]
  if (mode) syncModeParamsFromPreset(mode)
  message.value = `${tab?.label || id} · ${mode?.title || modeId}`
  if (id === "alpha") void api.savePlatformPrefs({ default_signal: id }).catch(() => undefined)
  scheduleRefreshPicks()
}

function pickSignalMode(modeId: string) {
  modeBySignal[signalId.value] = modeId
  const mode = currentTab.value.modes.find((m) => m.id === modeId)
  if (mode) syncModeParamsFromPreset(mode)
  message.value = `${currentTab.value.label} · ${mode?.title || modeId}`
  scheduleRefreshPicks()
}

function toggleAuto() {
  if (!autoRunning.value && (isNote.value || !canUseTradeTickers.value)) {
    error.value = isNote.value ? "Для NoteTorch доступен снимок сигнала." : tradeTickersError
    return
  }
  if (!autoRunning.value && !dryRun.value && confirm.value !== "auto") {
    confirm.value = "auto"
    return
  }
  confirm.value = null
  void guard(async () => {
    if (autoRunning.value) {
      await api.autoLiveStop()
      message.value = "Авто остановлен"
      return
    }
    if (!isNote.value && !model.value) throw new Error("Выберите alpha-модель")
    const body = proposeBody()
    await api.autoLiveStart({
      model: body.model,
      tickers: tradeTickers.value,
      dry_run: dryRun.value,
      allow_real: !dryRun.value && effMode.value === "real",
      signal: signalId.value,
      auto_leverage: body.auto_leverage,
      leverage: body.leverage,
      weight_mode: body.weight_mode,
      topk: body.topk,
      use_meta_size: body.use_meta_size,
      rebalance_every: body.rebalance_every,
    })
    message.value = dryRun.value
      ? `Авто: ${currentTab.value.label} · ${currentMode.value.label} · ${autoLevLabel.value} (без заявок)`
      : `Авто: ${currentTab.value.label} · ${currentMode.value.label} · ${autoLevLabel.value}`
  })
}

async function runAutoSim() {
  simError.value = ""
  if (isNote.value || !canUseTradeTickers.value) {
    simError.value = isNote.value ? "Историческая симуляция терминала доступна для Alpha." : tradeTickersError
    return
  }
  if (!isNote.value && !model.value) {
    simError.value = "Для «Своя» выберите checkpoint в шапке"
    return
  }
  if (!simFrom.value || !simTo.value) {
    simError.value = "Укажите даты"
    return
  }
  if (simFrom.value > simTo.value) {
    simError.value = "Дата «с» должна быть ≤ «по»"
    return
  }
  simBusy.value = true
  try {
    const body = proposeBody()
    const res = await api.autoLiveSimulate({
      date_from: simFrom.value,
      date_to: simTo.value,
      model: body.model,
      tickers: tradeTickers.value,
      signal: signalId.value,
      cash: equity.value ?? 1_000_000,
      weight_mode: body.weight_mode,
      topk: body.topk,
      use_meta_size: body.use_meta_size,
      rebalance_every: body.rebalance_every,
      auto_leverage: body.auto_leverage,
      leverage: body.leverage,
    })
    simRunId.value = res.run_id
    simMetrics.value = (res.metrics as Record<string, unknown>) || null
    if (res.equity?.time?.length) {
      simEquity.value = { time: res.equity.time, equity: res.equity.equity }
    } else if (res.run_id) {
      const eq = await api.simEquity(res.run_id).catch(() => null)
      simEquity.value = eq ? { time: eq.time, equity: eq.equity } : null
    } else {
      simEquity.value = null
    }
    if (Array.isArray(res.trades) && res.trades.length) {
      simTrades.value = res.trades
      simTradesTotal.value = Number(res.trades_total ?? res.trades.length)
    } else if (res.run_id) {
      const tr = await api.simTrades(res.run_id, 400).catch(() => null)
      simTrades.value = tr?.trades || []
      simTradesTotal.value = Number(tr?.total ?? 0)
    } else {
      simTrades.value = []
      simTradesTotal.value = 0
    }
    message.value =
      `Симуляция ${currentTab.value.short} · ${simFrom.value}…${simTo.value}` +
      ` · ${simTradesTotal.value} сделок · ret ${simRetLabel.value}`
  } catch (e) {
    simError.value = e instanceof Error ? e.message : String(e)
    simMetrics.value = null
    simEquity.value = null
    simTrades.value = []
  } finally {
    simBusy.value = false
  }
}

function onConfirm() {
  if (confirm.value === "connect") connect()
  else if (confirm.value === "auto") toggleAuto()
}

watch(algo, (a) => {
  if (a !== "model" && workTab.value === "auto") workTab.value = "desk"
})

watch(signalId, (id) => {
  if (id === "note_torch") workTab.value = "desk"
  try {
    localStorage.setItem("traider_trade_signal", id)
    localStorage.setItem("traider_trade_signal_modes", JSON.stringify(modeBySignal))
  } catch {
    /* ignore */
  }
})

watch(tradeTickers, () => {
  pickTargets.value = []
  if (canUseTradeTickers.value) scheduleRefreshPicks()
  else {
    void refreshPicks()
    pickBusy.value = false
  }
})

watch(
  modeBySignal,
  () => {
    try {
      localStorage.setItem("traider_trade_signal_modes", JSON.stringify(modeBySignal))
    } catch {
      /* ignore */
    }
  },
  { deep: true },
)

function onPrefsUpdated() {
  void loadPlatformPrefs({ applySignal: false })
}

function applyTradeHandoff() {
  const intent = route.query.mode
  if (intent !== "manual" && intent !== "auto") return
  algo.value = "model"
  signalId.value = "alpha"
  workTab.value = intent === "auto" ? "auto" : "desk"
  const id = route.query.model
  if (typeof id === "string" && id) {
    if (models.alphaModels.some((item) => item.id === id)) models.pick(id)
    else message.value = "Модель из прогона недоступна. Выберите сохранённую модель."
  }
}

watch(() => [route.query.mode, route.query.model], applyTradeHandoff)

onMounted(async () => {
  await Promise.all([rl.init(), models.load("alpha"), loadPlatformPrefs({ applySignal: false })])
  // RL zip нельзя скорить как α — если в localStorage остался rl-id, сброс на первый α
  if (models.selected?.kind === "rl" || (models.selectedId && !models.alphaModels.some((m) => m.id === models.selectedId))) {
    const first = models.alphaModels[0]
    if (first) models.pick(first.id)
  }
  try {
    // Приоритет: localStorage пользователя → default prefs
    const saved = localStorage.getItem("traider_trade_signal")
    if (saved && SIGNAL_TABS.some((t) => t.id === saved)) {
      signalId.value = saved as SignalId
    } else {
      await loadPlatformPrefs({ applySignal: true })
    }
    const modesRaw = localStorage.getItem("traider_trade_signal_modes")
    if (modesRaw) {
      const parsed = JSON.parse(modesRaw) as Record<string, string>
      for (const t of SIGNAL_TABS) {
        if (parsed[t.id] && t.modes.some((m) => m.id === parsed[t.id])) {
          modeBySignal[t.id] = parsed[t.id]
        }
      }
    }
  } catch {
    /* ignore */
  }
  applyTradeHandoff()
  syncModeParamsFromPreset(currentMode.value)
  await refresh()
  if (phase.value === "work" && algo.value === "model") scheduleRefreshPicks()
  timer = window.setInterval(() => void refresh(), 4000)
  window.addEventListener("traider-prefs-updated", onPrefsUpdated)
})
onBeforeUnmount(() => {
  if (timer) window.clearInterval(timer)
  if (pickTimer != null) window.clearTimeout(pickTimer)
  window.removeEventListener("traider-prefs-updated", onPrefsUpdated)
})

watch(
  () => [modeParams.topk, modeParams.reb, modeParams.use_meta_size, signalId.value, currentMode.value.id] as const,
  () => {
    if (phase.value === "work" && algo.value === "model") scheduleRefreshPicks()
  },
)

watch(
  () => [phase.value, algo.value] as const,
  ([p, a]) => {
    if (p === "work" && a === "model") scheduleRefreshPicks()
  },
)
</script>

<template>
  <div class="flex h-full min-h-0 flex-1 flex-col gap-2" data-testid="trade-view">
    <div class="flex shrink-0 flex-wrap items-center gap-2">
      <div class="min-w-0 flex-1">
        <h1 class="text-lg font-semibold tracking-tight">Торговля</h1>
        <p class="text-xs text-muted-foreground">
          <template v-if="phase === 'account'">1 · Счёт — виртуальный или БКС</template>
          <template v-else-if="phase === 'algo'">
            2 · Алгоритм · {{ effMode === 'real' ? 'реальный БКС' : 'виртуальный' }}
          </template>
          <template v-else>
            {{ effMode === 'real' ? 'Реальный БКС' : 'Виртуальный счёт' }}
            ·
            {{
              algo === 'model'
                ? `${currentTab.label} · ${currentMode.label}`
                : 'Новости (LLM)'
            }}
          </template>
        </p>
      </div>

      <label
        v-if="algo === 'model' && !isNote"
        class="flex min-w-[14rem] max-w-md flex-1 flex-col text-[10px] uppercase text-muted-foreground"
      >
        Своя модель
        <select
          class="mt-1 flex h-9 w-full rounded-md border border-input bg-muted/30 px-2 text-sm normal-case tracking-normal text-foreground"
          data-testid="trade-model-select"
          :value="model?.id || ''"
          @change="models.pick(($event.target as HTMLSelectElement).value)"
        >
          <option disabled value="">Нет α-checkpoint</option>
          <option v-for="m in models.alphaModels" :key="m.id" :value="m.id">
            α · {{ m.name }}
            <template v-if="m.tickers?.length"> · {{ m.tickers.length }} тик.</template>
          </option>
        </select>
      </label>

      <Badge v-if="autoRunning" variant="success" class="normal-case tracking-normal">
        авто · цикл {{ auto?.cycle ?? 0 }}
      </Badge>

      <template v-if="phase === 'work'">
        <div
          v-if="algo === 'model' && !isNote"
          class="grid grid-cols-2 gap-1 rounded-md border border-border p-1"
        >
          <button
            v-for="t in ([['desk', 'Терминал'], ['auto', 'Авто']] as const)"
            :key="t[0]"
            type="button"
            class="h-9 rounded px-3 text-sm font-medium transition-colors"
            :data-testid="`trade-tab-${t[0] === 'desk' ? 'manual' : 'auto'}`"
            :class="workTab === t[0] ? 'bg-primary/15 text-primary' : 'text-muted-foreground'"
            @click="workTab = t[0]"
          >
            {{ t[1] }}
          </button>
        </div>
        <Button size="sm" variant="outline" :disabled="busy" @click="disconnect">Отключить</Button>
      </template>
    </div>

    <!-- Phase 1: account -->
    <div
      v-if="phase === 'account'"
      class="mx-auto flex w-full max-w-xl flex-1 flex-col justify-center gap-4 py-6"
      data-testid="trade-phase-account"
    >
      <div>
        <p class="text-sm font-medium">Подключение счёта</p>
        <p class="mt-1 text-xs text-muted-foreground">
          {{ route.query.mode === "auto" ? "Подключите счёт для автоторговли. Заявки по умолчанию отключены." : "Выберите счёт для работы в терминале." }}
        </p>
      </div>
      <div class="grid grid-cols-2 gap-2">
        <button
          v-for="m in (['virtual', 'real'] as const)"
          :key="m"
          type="button"
          class="rounded-lg border px-3 py-4 text-left transition-colors"
          :class="mode === m ? 'border-primary bg-primary/10' : 'border-border hover:bg-muted/40'"
          :data-testid="`trade-mode-${m}`"
          @click="mode = m"
        >
          <p class="text-sm font-semibold">{{ m === 'virtual' ? 'Виртуальный' : 'Реальный БКС' }}</p>
          <p class="mt-1 text-[11px] text-muted-foreground">
            {{ m === 'virtual' ? 'Бумажная торговля без токена' : 'Боевые заявки через BCS' }}
          </p>
        </button>
      </div>
      <Button class="h-11 w-full" :disabled="busy" data-testid="trade-connect" @click="connect">
        Подключить · {{ mode === 'virtual' ? 'виртуальный' : 'БКС' }}
      </Button>
    </div>

    <!-- Phase 2: algorithm -->
    <div
      v-else-if="phase === 'algo'"
      class="mx-auto flex w-full max-w-3xl flex-1 flex-col justify-center gap-4 py-6"
      data-testid="trade-phase-algo"
    >
      <div class="flex flex-wrap items-end justify-between gap-2">
        <div>
          <p class="text-sm font-medium">Выберите способ торговли</p>
          <p class="mt-1 text-xs text-muted-foreground">
            Модели считают оценки по ценам. Новости — по заголовкам СМИ.
          </p>
        </div>
        <Button size="sm" variant="ghost" @click="disconnect">Отключить счёт</Button>
      </div>
      <div class="grid gap-3 sm:grid-cols-2">
        <button
          type="button"
          class="group rounded-xl border border-border bg-muted/20 p-5 text-left transition-colors hover:border-primary/50 hover:bg-primary/5"
          data-testid="trade-algo-model"
          @click="pickAlgo('model')"
        >
          <div class="mb-3 flex h-10 w-10 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
            <Brain class="h-5 w-5" />
          </div>
          <p class="text-base font-semibold tracking-tight">Модели</p>
          <p class="mt-1 text-xs leading-relaxed text-muted-foreground">
            Факторы, нейросеть или свой checkpoint — ручная торговля и авто.
          </p>
          <p class="mt-3 text-[11px] font-medium text-primary opacity-0 transition-opacity group-hover:opacity-100">
            Открыть →
          </p>
        </button>
        <button
          type="button"
          class="group rounded-xl border border-border bg-muted/20 p-5 text-left transition-colors hover:border-sky-500/50 hover:bg-sky-500/5"
          data-testid="trade-algo-llm"
          @click="pickAlgo('llm')"
        >
          <div class="mb-3 flex h-10 w-10 items-center justify-center rounded-lg bg-sky-500/15 text-sky-700 dark:text-sky-300">
            <Newspaper class="h-5 w-5" />
          </div>
          <p class="text-base font-semibold tracking-tight">Новости</p>
          <p class="mt-1 text-xs leading-relaxed text-muted-foreground">
            Оценка по заголовкам: купить / держать / продать.
          </p>
          <p class="mt-3 text-[11px] font-medium text-sky-600 opacity-0 transition-opacity group-hover:opacity-100 dark:text-sky-300">
            Открыть →
          </p>
        </button>
      </div>
    </div>

    <p v-if="error" class="shrink-0 text-sm text-destructive">{{ error }}</p>

    <!-- Phase 3: workspace -->
    <template v-if="phase === 'work'">
      <div
        v-if="algo === 'model'"
        class="shrink-0 space-y-2"
        data-testid="trade-signal-tabs"
      >
        <div class="flex flex-wrap items-center gap-1">
          <button
            v-for="t in SIGNAL_TABS"
            :key="t.id"
            type="button"
            class="rounded-md px-3 py-1.5 text-sm font-medium transition-colors"
            :data-testid="`trade-signal-tab-${t.id}`"
            :class="
              signalId === t.id
                ? 'bg-primary/15 text-primary'
                : 'text-muted-foreground hover:bg-muted/40'
            "
            @click="pickSignal(t.id)"
          >
            {{ t.short }}
          </button>
          <span class="mx-1 h-4 w-px bg-border" />
          <button
            type="button"
            class="rounded-md px-2 py-1.5 text-xs text-muted-foreground hover:text-foreground"
            data-testid="trade-switch-llm"
            @click="pickAlgo('llm')"
          >
            Новости
          </button>
          <Button
            class="ml-auto"
            size="sm"
            variant="ghost"
            :disabled="pickBusy || !canUseTradeTickers || (!isNote && !model)"
            data-testid="trade-picks-refresh"
            @click="refreshPicks"
          >
            <RefreshCw class="h-3.5 w-3.5" :class="pickBusy ? 'animate-spin' : ''" />
            {{ pickBusy ? '…' : 'Обновить' }}
          </Button>
        </div>

        <div v-if="!isNote" class="flex flex-wrap gap-1" data-testid="trade-signal-modes">
          <button
            v-for="m in currentTab.modes"
            :key="m.id"
            type="button"
            class="rounded-full border px-3 py-1 text-xs font-medium transition-colors"
            :data-testid="`trade-signal-mode-${m.id}`"
            :class="
              currentMode.id === m.id
                ? 'border-primary bg-primary/15 text-primary'
                : 'border-border text-muted-foreground hover:bg-muted/40'
            "
            @click="pickSignalMode(m.id)"
          >
            {{ m.label }}
          </button>
        </div>

        <div data-testid="trade-picks">
          <p v-if="pickError" class="text-xs text-destructive">{{ pickError }}</p>
          <p v-else-if="!canUseTradeTickers" class="text-xs text-muted-foreground">{{ tradeTickersError }}</p>
          <p v-else-if="pickBusy && !pickTargets.length" class="text-xs text-muted-foreground">Считаем…</p>

          <ul v-if="isNote && pickTargets.length" class="divide-y divide-border" data-testid="trade-note-signals">
            <li v-for="row in pickTargets" :key="row.ticker" class="flex items-center justify-between gap-3 py-1 text-sm">
              <span class="font-medium">{{ row.ticker }}</span>
              <span>{{ row.side === 'long' ? 'Лонг' : row.side === 'short' ? 'Шорт' : 'Вне позиции' }}</span>
              <span class="text-muted-foreground">{{ num(row.price ?? null, 2) }}</span>
            </li>
          </ul>
          <div
            v-else-if="!isNote && modeIsTopk && (longPicks.length || shortPicks.length)"
            class="grid gap-2 md:grid-cols-2"
          >
            <div class="overflow-hidden rounded-md border border-border">
              <p class="border-b border-border bg-muted/30 px-2 py-1 text-[10px] font-semibold uppercase text-buy">
                Покупать
              </p>
              <button
                v-for="(r, i) in longPicks"
                :key="'L' + r.ticker"
                type="button"
                class="flex w-full items-center gap-2 border-b border-border px-2 py-1.5 text-left last:border-0 hover:bg-buy/10"
                @click="openTickerInTerminal(r.ticker)"
              >
                <span class="w-4 text-[10px] text-muted-foreground">{{ i + 1 }}</span>
                <span class="text-sm font-semibold">{{ r.ticker }}</span>
                <span class="ml-auto text-xs text-buy">{{ fmtScore(r.score) }}</span>
              </button>
            </div>
            <div class="overflow-hidden rounded-md border border-border">
              <p class="border-b border-border bg-muted/30 px-2 py-1 text-[10px] font-semibold uppercase text-sell">
                Продавать
              </p>
              <button
                v-for="(r, i) in shortPicks"
                :key="'S' + r.ticker"
                type="button"
                class="flex w-full items-center gap-2 border-b border-border px-2 py-1.5 text-left last:border-0 hover:bg-sell/10"
                @click="openTickerInTerminal(r.ticker)"
              >
                <span class="w-4 text-[10px] text-muted-foreground">{{ i + 1 }}</span>
                <span class="text-sm font-semibold">{{ r.ticker }}</span>
                <span class="ml-auto text-xs text-sell">{{ fmtScore(r.score) }}</span>
              </button>
            </div>
          </div>

          <div v-else-if="!isNote && (modeIsZ || modeIsFinRlx) && weightedPicks.length" class="overflow-hidden rounded-md border border-border">
            <button
              v-for="r in weightedPicks"
              :key="'W' + r.ticker"
              type="button"
              class="flex w-full items-center gap-2 border-b border-border px-2 py-1.5 text-left last:border-0 hover:bg-muted/40"
              @click="openTickerInTerminal(r.ticker)"
            >
              <span class="w-14 text-sm font-semibold">{{ r.ticker }}</span>
              <div class="relative h-1.5 min-w-0 flex-1 rounded-full bg-muted">
                <div
                  class="absolute inset-y-0 left-0 rounded-full"
                  :class="r.weight >= 0 ? 'bg-buy' : 'bg-sell'"
                  :style="{ width: `${Math.min(100, (Math.abs(r.weight) / maxAbsWeight) * 100)}%` }"
                />
              </div>
              <span class="w-12 text-right text-xs" :class="r.weight >= 0 ? 'text-buy' : 'text-sell'">
                {{ fmtPct(r.weight) }}
              </span>
            </button>
          </div>
        </div>
      </div>

      <div
        v-else
        class="flex shrink-0 items-center gap-2"
        data-testid="trade-algo-switch"
      >
        <Button size="sm" variant="ghost" data-testid="trade-switch-model" @click="pickAlgo('model')">
          ← Модели
        </Button>
        <span class="text-sm text-muted-foreground">Новости</span>
      </div>

      <p v-if="algo === 'model' && isNote" class="text-sm text-muted-foreground" data-testid="trade-note-diagnostics">
        Диагностика NoteTorch по последней закрытой свече. Автоторговля и симуляция в терминале доступны для Alpha.
      </p>
      <div v-else-if="workTab === 'desk'" class="min-h-0 flex-1">
        <LiveTerminal
          :key="`${algo || 'model'}-${signalId}`"
          class="h-full min-h-[640px]"
          embedded
          :algo="algo || 'model'"
        />
      </div>

      <div v-else class="min-h-0 flex-1 overflow-auto pb-6">
        <div class="mx-auto w-full max-w-2xl space-y-4">
          <div class="grid grid-cols-3 gap-3">
            <Stat label="Капитал" :value="money(equity)" />
            <Stat label="Кэш" :value="money(cash)" />
            <Stat label="Позиций" :value="positions.length" />
          </div>
          <Button
            class="h-12 w-full text-base"
            :variant="autoRunning ? 'destructive' : 'default'"
            :disabled="busy || (!autoRunning && !canUseTradeTickers)"
            data-testid="trade-auto-toggle"
            @click="toggleAuto"
          >
            {{ autoRunning ? 'Стоп' : `Авто · ${currentTab.short}` }}
          </Button>
          <div class="flex items-center justify-between text-xs text-muted-foreground">
            <span>{{ tradeTickers.length }} акций · {{ currentMode.label }} · {{ autoLevLabel }}</span>
            <button
              type="button"
              class="rounded border border-border px-2 py-1"
              :class="dryRun ? 'text-primary' : 'text-sell'"
              :disabled="autoRunning"
              data-testid="trade-dry-run"
              @click="dryRun = !dryRun"
            >
              {{ dryRun ? 'Тест (без заявок)' : 'Боевой' }}
            </button>
          </div>
          <div class="flex flex-wrap items-center gap-1" data-testid="trade-auto-leverage">
            <span class="text-[10px] uppercase text-muted-foreground">Плечо</span>
            <button
              type="button"
              class="rounded border px-2 py-0.5 text-[11px] font-semibold"
              :class="
                leverageMode === 'auto'
                  ? 'border-primary bg-primary/10 text-primary'
                  : 'border-border text-muted-foreground'
              "
              :disabled="autoRunning"
              @click="leverageMode = 'auto'"
            >
              Авто
            </button>
            <button
              v-for="n in leverageChoices"
              :key="'autolev' + n"
              type="button"
              class="rounded border px-2 py-0.5 text-[11px] font-semibold"
              :class="
                leverageMode === n
                  ? 'border-primary bg-primary/10 text-primary'
                  : 'border-border text-muted-foreground'
              "
              :disabled="autoRunning"
              @click="leverageMode = n"
            >
              ×{{ n }}
            </button>
          </div>
          <DataTable v-if="rows.length" :columns="cols" :rows="rows" />

          <div class="space-y-2 border-t border-border pt-4" data-testid="trade-auto-sim">
            <div class="flex items-baseline justify-between gap-2">
              <p class="text-sm font-medium">Симуляция по датам</p>
              <Badge v-if="simRunId" variant="secondary" class="normal-case tracking-normal">
                {{ simRunId }}
              </Badge>
            </div>
            <p class="text-[11px] text-muted-foreground">
              {{ currentTab.label }} · {{ currentMode.label }} — история сделок модели на выбранном периоде
            </p>
            <div class="grid grid-cols-2 gap-2">
              <label class="block text-[10px] uppercase text-muted-foreground">
                С
                <Input v-model="simFrom" type="date" class="mt-1" data-testid="trade-sim-from" />
              </label>
              <label class="block text-[10px] uppercase text-muted-foreground">
                По
                <Input v-model="simTo" type="date" class="mt-1" data-testid="trade-sim-to" />
              </label>
            </div>
            <Button
              class="w-full"
              variant="outline"
              :disabled="simBusy || !canUseTradeTickers"
              data-testid="trade-sim-run"
              @click="runAutoSim"
            >
              {{ simBusy ? 'Считаем…' : 'Запустить симуляцию' }}
            </Button>
            <p v-if="simError" class="text-sm text-destructive">{{ simError }}</p>

            <div v-if="simMetrics" class="grid grid-cols-2 gap-2 sm:grid-cols-4">
              <Stat label="Доходность" :value="simRetLabel" />
              <Stat
                label="Sharpe"
                :value="
                  toNum(simMetrics.sharpe) != null
                    ? Number(simMetrics.sharpe).toFixed(2)
                    : '—'
                "
              />
              <Stat
                label="Max DD"
                :value="
                  toNum(simMetrics.max_dd) != null
                    ? `${(Number(simMetrics.max_dd) * 100).toFixed(1)}%`
                    : '—'
                "
              />
              <Stat label="Сделок" :value="simTradesTotal" />
              <Stat
                label="Плечо прогона"
                :value="
                  toNum((simMetrics.engine as Record<string, unknown> | undefined)?.leverage) != null
                    ? `×${Number((simMetrics.engine as Record<string, unknown>).leverage)}`
                    : autoLevLabel
                "
              />
            </div>
            <EquityChart
              v-if="simEquity?.equity?.length"
              :times="simEquity.time"
              :equity="simEquity.equity"
              :height="160"
              class="h-40 w-full"
            />
            <DataTable
              v-if="simTradeRows.length"
              :columns="simTradeCols"
              :rows="simTradeRows"
            />
            <p
              v-else-if="simRunId && !simBusy"
              class="text-xs text-muted-foreground"
            >
              Прогон готов, сделок нет за период
            </p>
          </div>
        </div>
      </div>
    </template>

    <ConfirmBar
      :open="confirm != null"
      :title="confirm === 'connect' ? 'Реальный счёт БКС?' : 'Боевой авто-режим?'"
      :confirm-label="confirm === 'connect' ? 'Подключить' : 'Запустить'"
      @confirm="onConfirm"
      @cancel="confirm = null"
    />
  </div>
</template>
