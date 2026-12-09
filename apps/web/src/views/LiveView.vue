<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from "vue"
import { ChevronLeft, ChevronRight, Link2, Link2Off, RefreshCw, RotateCcw, Sparkles } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Badge from "@/components/ui/Badge.vue"
import Input from "@/components/ui/Input.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import DataTable from "@/components/desk/DataTable.vue"
import ConfirmBar from "@/components/desk/ConfirmBar.vue"
import OhlcChart from "@/components/charts/OhlcChart.vue"
import TrainWfTimeChart from "@/components/charts/TrainWfTimeChart.vue"
import { api, type Candle, type ModelCatalogEntry, type TickerInfo } from "@/lib/api"
import type { LabQuality } from "@/lib/labQuality"
import { TIMEFRAMES } from "@/lib/utils"
import type { ChartBarClick } from "@/components/charts/LwChart.vue"
import { useModelsStore } from "@/stores/models"

const props = withDefaults(
  defineProps<{
    /** Dedicated workspace: model α/RL, LLM news, or legacy mixed */
    algo?: "manual" | "model" | "llm" | "all"
    /** Trade shell owns connect — compress session chrome */
    embedded?: boolean
    catalogModel?: ModelCatalogEntry | null
  }>(),
  { algo: "all", embedded: false },
)

type BottomTab = "positions" | "orders" | "cash"
type MobileTab = "chart" | "trade" | "account"
type ChartPane = "ohlc" | "train" | "llm"
type LlmMode = "advisor" | "trade"

const LLM_OK_INTERVALS = new Set([30, 60, 4, 24, 7, 31])
const isModelAlgo = computed(() => props.algo === "model" || props.algo === "all")
const isLlmAlgo = computed(() => props.algo === "llm" || props.algo === "all")
const chartTimeframes = computed(() =>
  props.algo === "llm" ? TIMEFRAMES.filter((t) => LLM_OK_INTERVALS.has(t.interval)) : TIMEFRAMES,
)

type LlmAssess = {
  ok: boolean
  side?: "BUY" | "HOLD" | "SELL"
  confidence?: number
  summary?: string
  points?: string[]
  risks?: string[]
  news?: Array<{ title: string; url?: string | null; source?: string; published?: string | null }>
  provider?: string
  model?: string
  error?: string
  llm_error?: string
}

const status = shallowRef<Record<string, unknown> | null>(null)
const portfolio = shallowRef<Record<string, unknown> | null>(null)
const positions = shallowRef<Array<Record<string, unknown>>>([])
const cashBalances = shallowRef<Array<Record<string, unknown>>>([])
const depoLimits = shallowRef<Array<Record<string, unknown>>>([])
const orders = shallowRef<Array<Record<string, unknown>>>([])
const books = shallowRef<Record<string, unknown>>({})
const quotes = shallowRef<Record<string, unknown>>({})
const candles = shallowRef<Candle[]>([])
const tickersAll = shallowRef<TickerInfo[]>([])
const margin = shallowRef<Record<string, unknown> | null>(null)
const buyable = shallowRef<
  Array<{
    ticker: string
    name?: string
    price: number
    lot: number
    lot_cost: number
    max_lots: number
    max_shares?: number
    price_source?: string
    lot_source?: string
  }>
>([])
const buyableMeta = shallowRef<{ cash?: number; n?: number; sources?: Record<string, string> }>({})

const mode = ref<"virtual" | "real">("virtual")
const cash = ref(1_000_000)
const watchInput = ref("SBER,GAZP,LKOH,YDEX")
const selected = ref("SBER")
const side = ref<"buy" | "sell">("buy")
const orderType = ref<"market" | "limit">("market")
const qty = ref(1)
const limitPrice = ref<number | undefined>(undefined)
const stopLoss = ref<number | undefined>(undefined)
const takeProfit = ref<number | undefined>(undefined)
const leverage = ref(1)
const chartInterval = ref(10)
const chartPane = ref<ChartPane>("ohlc")
const labQuality = shallowRef<LabQuality | null>(null)
const llmMode = ref<LlmMode>("advisor")
const llmBusy = ref(false)
const llmError = ref("")
const llmAssess = shallowRef<LlmAssess | null>(null)
const llmStatusOk = ref<boolean | null>(null)
let llmDebounce: number | undefined
let llmReqSeq = 0
const replayMode = ref(false)
const replayIdx = ref(-1)
const simActive = ref(false)
const simPlaying = ref(false)
const simBusy = ref(false)
const simProgress = ref("")
/** Локальный счёт симуляции (цена = бар курсора), отдельно от BCS. */
const simCash = ref<number | null>(null)
const simPositions = ref<Record<string, { shares: number; avg: number; lot: number; debt: number }>>({})
const simTrades = shallowRef<
  Array<{ time: number; side: "buy" | "sell"; ticker: string; price: number; lots: number; barIndex: number; leverage: number }>
>([])
/** Нельзя отматывать раньше первой сделки в этой симуляции. */
const simFloorBar = ref(4)
let simPlayTimer: number | undefined

const models = useModelsStore()
const scoreModel = computed(() => props.embedded ? props.catalogModel : models.selected)
const scoreBusy = ref(false)
const scoreRows = shallowRef<Array<{ ticker: string; score: number; close?: number | null; time?: number | null }>>([])
const scoreSeries = shallowRef<Array<{ time: number; score: number }>>([])
const scoreNote = ref("")
const scoreError = ref("")
const chartMenu = ref<{
  x: number
  y: number
  price: number
  time: number
  barIndex: number
} | null>(null)

function tfShortLabel(interval: number) {
  const map: Record<number, string> = {
    1: "1м",
    10: "10м",
    30: "30м",
    60: "1ч",
    4: "4ч",
    24: "1д",
    7: "1н",
    31: "1мес",
  }
  return map[interval] ?? String(interval)
}

function llmIntervalForAssess(): number {
  const iv = chartInterval.value
  if (LLM_OK_INTERVALS.has(iv)) return iv
  return 30 // alpha sim may stay on 10м — LLM смотрит ≥30м
}
const error = ref("")
const message = ref("")
const confirmReal = ref(false)
const busy = ref(false)
const showSession = ref(false)
const onlyAffordable = ref(false)
const autoWatch = ref(true)
const autoWatchApplied = ref(false)
const tickerSearch = ref("")
const universe = shallowRef<
  Array<{
    ticker: string
    name?: string
    price?: number | null
    lot?: number
    lot_cost?: number | null
    bcs?: boolean
  }>
>([])
const universeMeta = shallowRef<{
  total?: number
  bcs_n?: number
  board_n?: number
  sources?: Record<string, string>
}>({})
const universeBusy = ref(false)
const universeError = ref("")
let universeTimer: number | undefined
const bottomTab = ref<BottomTab>("positions")
const mobileTab = ref<MobileTab>("chart")
const chartHeight = ref(320)
const chartBox = ref<HTMLElement | null>(null)

let timer: number | undefined
let chartTimer: number | undefined
let ro: ResizeObserver | undefined
let lastBuyableAt = 0

const connected = computed(() => Boolean(status.value?.connected))
const tokenOk = computed(() => Boolean(status.value?.token_configured))
const wsOk = computed(() => Boolean(status.value?.ws_connected))
const tradingMode = computed(() =>
  String(status.value?.trading_mode || status.value?.mode || mode.value),
)
const modeLabel = computed(() => {
  const m = tradingMode.value
  if (m === "real") return "реальный БКС"
  if (m === "virtual") return "виртуальный"
  return m || "офлайн"
})

const watchList = computed(() =>
  watchInput.value
    .split(/[,\s]+/)
    .map((t) => t.trim().toUpperCase())
    .filter(Boolean),
)

const buyableMap = computed(() => {
  const m = new Map<string, (typeof buyable.value)[number]>()
  for (const row of buyable.value) m.set(row.ticker.toUpperCase(), row)
  return m
})

const filteredWatch = computed(() => {
  if (!onlyAffordable.value || !buyable.value.length) return watchList.value
  return watchList.value.filter((t) => buyableMap.value.has(t))
})

const filteredDataTickers = computed(() => {
  const q = tickerSearch.value.trim().toUpperCase()
  // только API universe / buyable — без локального parquet tickersAll
  if (onlyAffordable.value && buyable.value.length) {
    return buyable.value
      .filter((r) => !q || r.ticker.includes(q) || (r.name || "").toUpperCase().includes(q))
      .slice(0, 200)
      .map((r) => ({
        ticker: r.ticker,
        label: r.ticker,
        hint: fmt(r.price, 2),
        row: r,
      }))
  }
  return universe.value
    .filter((r) => !q || r.ticker.includes(q) || (r.name || "").toUpperCase().includes(q))
    .slice(0, 300)
    .map((r) => ({
      ticker: r.ticker,
      label: r.ticker,
      hint: r.price != null ? fmt(r.price, 2) : "",
      row: null as (typeof buyable.value)[number] | null,
    }))
})

async function loadUniverse(force = false) {
  universeBusy.value = true
  universeError.value = ""
  try {
    const res = await api.liveUniverse({
      q: tickerSearch.value.trim() || undefined,
      limit: 5000,
      force,
    })
    universe.value = res.instruments || []
    universeMeta.value = {
      total: res.total ?? res.n,
      bcs_n: res.bcs_n,
      board_n: res.board_n,
      sources: res.sources,
    }
  } catch (e) {
    universeError.value = e instanceof Error ? e.message : String(e)
    console.warn("universe", e)
  } finally {
    universeBusy.value = false
  }
}

function scheduleUniverse() {
  if (universeTimer != null) window.clearTimeout(universeTimer)
  universeTimer = window.setTimeout(() => void loadUniverse(false), 280)
}

const replayCursorLabel = computed(() => {
  const all = candles.value
  const i = replayIdx.value
  if (!replayMode.value || i < 0 || i >= all.length) return ""
  const t = all[i]?.time
  if (t == null) return ""
  const d = new Date(Number(t) * 1000)
  if (Number.isNaN(d.getTime())) return ""
  return d.toLocaleString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    year: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  })
})

const selectedBuyable = computed(() => buyableMap.value.get(selected.value.toUpperCase()) || null)
const canBuySelected = computed(() => {
  if (!onlyAffordable.value) return true
  if (!buyable.value.length) return true
  return Boolean(selectedBuyable.value)
})
const orderLots = computed(() => Math.max(1, Math.floor(Number(qty.value) || 1)))
const orderShares = computed(() => {
  if (simActive.value || replayMode.value) {
    const t = selected.value.toUpperCase()
    const posLot = simPositions.value[t]?.lot
    const lot =
      side.value === "sell" && posLot
        ? Math.max(1, posLot)
        : simLotSize(selected.value)
    return orderLots.value * lot
  }
  const lot = selectedBuyable.value?.lot || simLotSize(selected.value)
  return orderLots.value * lot
})
const orderNotional = computed(() => {
  if (simActive.value || replayMode.value) {
    const c = cursorCandle()
    const px = c ? Number(c.close) : NaN
    if (!Number.isFinite(px) || px <= 0) return null
    return px * orderShares.value
  }
  const px =
    selectedBuyable.value?.price ??
    mid.value ??
    Number(quoteLast(selected.value))
  if (!Number.isFinite(Number(px)) || Number(px) <= 0) return null
  return Number(px) * orderShares.value
})
const orderMargin = computed(() => {
  const n = orderNotional.value
  if (n == null) return null
  const lev = Math.max(1, Number(leverage.value) || 1)
  return n / lev
})
const orderLotCost = computed(() => selectedBuyable.value?.lot_cost ?? null)

/** При TF/симуляции — синтетический стакан от свечи курсора (без «настоящего» будущего). */
function syntheticBookFromCandle(c: Candle) {
  const px = Number(c.close)
  if (!Number.isFinite(px) || px <= 0) return { asks: [], bids: [] }
  const hi = Number(c.high)
  const lo = Number(c.low)
  const span = Math.max(px * 0.0015, Math.abs((Number.isFinite(hi) ? hi : px) - (Number.isFinite(lo) ? lo : px)) / 6, 0.01)
  const asks = Array.from({ length: 8 }, (_, i) => {
    const step = i + 1
    return { price: +(px + span * step).toFixed(6), quantity: 100 * step, qty: 100 * step }
  }).reverse()
  const bids = Array.from({ length: 8 }, (_, i) => {
    const step = i + 1
    return { price: +(px - span * step).toFixed(6), quantity: 100 * step, qty: 100 * step }
  })
  return { asks, bids }
}

function cursorCandle(): Candle | null {
  const all = candles.value
  if (!all.length) return null
  if ((simActive.value || replayMode.value) && replayIdx.value >= 0) {
    return all[Math.min(replayIdx.value, all.length - 1)] || null
  }
  return all[all.length - 1] || null
}

const book = computed(() => {
  if (simActive.value || replayMode.value) {
    const c = cursorCandle()
    if (c) return syntheticBookFromCandle(c)
  }
  const b = (books.value[selected.value] || {}) as {
    bids?: Array<{ price: number; quantity?: number; qty?: number }>
    asks?: Array<{ price: number; quantity?: number; qty?: number }>
  }
  const asks = [...(b.asks || [])].slice(0, 12).reverse()
  const bids = [...(b.bids || [])].slice(0, 12)
  return { asks, bids }
})

const mid = computed(() => {
  if (simActive.value || replayMode.value) {
    const px = Number(cursorCandle()?.close)
    if (Number.isFinite(px)) return px
  }
  const ask = book.value.asks.at(-1)?.price
  const bid = book.value.bids[0]?.price
  if (ask != null && bid != null) return (Number(ask) + Number(bid)) / 2
  const q = quotes.value[selected.value] as Record<string, unknown> | undefined
  const last = Number(q?.last ?? q?.lastPrice ?? q?.price)
  return Number.isFinite(last) ? last : null
})

function candleBarSec(): number {
  const all = candles.value
  if (all.length >= 2) {
    const a = Number(all[all.length - 1]?.time)
    const b = Number(all[all.length - 2]?.time)
    const d = Math.abs(a - b)
    if (Number.isFinite(d) && d > 0) return Math.max(60, Math.trunc(d))
  }
  const map: Record<number, number> = {
    1: 60,
    10: 600,
    30: 1800,
    60: 3600,
    4: 4 * 3600,
    24: 86400,
    7: 7 * 86400,
    31: 30 * 86400,
  }
  return map[chartInterval.value] ?? 600
}

/** Оценка на момент бара; не тянем устаревший хвост ряда на все новые свечи. */
function scoreAtTime(t: number | null | undefined): number | null {
  const series = scoreSeries.value
  if (!series.length || t == null || !Number.isFinite(Number(t))) return null
  let ts = Math.trunc(Number(t))
  if (ts > 1e14) ts = Math.trunc(ts / 1e9)
  else if (ts > 1e11) ts = Math.trunc(ts / 1e3)
  // ряд скоринга — 10м бары; на 1ч/1д свеча начинается раньше своих данных → берём оценку на конец бара
  const barSec = candleBarSec()
  if (barSec > 600) ts += barSec - 1
  let lo = 0
  let hi = series.length - 1
  let best = -1
  while (lo <= hi) {
    const mid = (lo + hi) >> 1
    const mt = series[mid]!.time
    if (mt <= ts) {
      best = mid
      lo = mid + 1
    } else {
      hi = mid - 1
    }
  }
  if (best < 0) return null
  const hit = series[best]!
  // больше ~3 баров отставания → нет актуальной оценки (иначе % «залипает»)
  const maxLag = Math.max(barSec, 600) * 3
  if (ts - hit.time > maxLag) return null
  return Number.isFinite(hit.score) ? hit.score : null
}

function formatScorePct(s: number): string {
  return (s * 100).toFixed(1)
}

const selectedScore = computed(() => {
  const t = selected.value.toUpperCase()
  // симуляция и живой график: оценка по времени курсора/последней свечи
  const c = cursorCandle()
  const sc = scoreAtTime(c?.time)
  if (sc != null) return { ticker: t, score: sc, close: c?.close ?? null }
  if (!(simActive.value || replayMode.value)) {
    // fallback на последнюю оценку тикера только если она свежая относительно графика
    const row = scoreRows.value.find((r) => r.ticker === t)
    const lastT = Number(candles.value[candles.value.length - 1]?.time)
    if (row && (row.time == null || !Number.isFinite(lastT) || lastT - row.time <= candleBarSec() * 3)) return row
    return null
  }
  return null
})

const catalogRankScore = computed(() => props.embedded && props.catalogModel?.algorithm_id === "train_alpha_rank")

function scoreLabel(value: number) {
  return catalogRankScore.value ? value.toFixed(3) : `${formatScorePct(value)}%`
}

const modelAdvice = computed(() => {
  const s = selectedScore.value?.score
  if (s == null || !Number.isFinite(s)) {
    return {
      side: "—" as const,
      label: "нет оценки",
      detail: scoreModel.value
        ? scoreBusy.value
          ? "Считаем оценку…"
          : scoreSeries.value.length
            ? "Нет оценки на этом баре (ряд устарел / дыра)"
            : "Нажмите «Оценить» или запустите симуляцию"
        : "Выберите модель сверху",
      tone: "muted" as const,
      pct: null as number | null,
    }
  }
  if (catalogRankScore.value) {
    return {
      side: "—" as const,
      label: "Ранговый скор",
      detail: `Скор модели: ${scoreLabel(s)}`,
      tone: "muted" as const,
      pct: null as number | null,
    }
  }
  const pct = Math.round(s * 1000) / 10
  if (s >= 0.58) {
    return {
      side: "BUY" as const,
      label: "Покупка",
      detail: `Модель: ${formatScorePct(s)}% вверх · рекомендуется long`,
      tone: "buy" as const,
      pct,
    }
  }
  if (s <= 0.42) {
    return {
      side: "SELL" as const,
      label: "Продажа",
      detail: `Модель: ${formatScorePct(s)}% вверх · рекомендуется short/выход`,
      tone: "sell" as const,
      pct,
    }
  }
  return {
    side: "HOLD" as const,
    label: "Нейтрально",
    detail: `Модель: ${formatScorePct(s)}% · без явного сигнала`,
    tone: "muted" as const,
    pct,
  }
})

/** Только текущий курсор — исторические BUY/SELL маркеры выглядели как ложный сигнал. */
const chartScoreMarkers = computed(() => {
  const c = cursorCandle()
  const sc = scoreAtTime(c?.time)
  if (c?.time == null || sc == null || catalogRankScore.value) return []
  const side: "buy" | "sell" | "hold" =
    sc >= 0.58 ? "buy" : sc <= 0.42 ? "sell" : "hold"
  return [
    {
      time: Number(c.time),
      score: sc,
      side,
      text: `${formatScorePct(sc)}%`,
    },
  ]
})

function activeTradeSignal(): string {
  if (props.embedded) return "alpha"
  if (typeof localStorage === "undefined") return "alpha"
  return localStorage.getItem("traider_trade_signal") || "alpha"
}

function canRequestScore(): boolean {
  if (props.embedded) return isModelAlgo.value && Boolean(props.catalogModel?.capabilities.signal)
  return activeTradeSignal() !== "alpha" || Boolean(scoreModel.value)
}

let scoreRefreshQueued = false
let scoreRefreshKey = ""
function maybeRefreshStaleScore() {
  if (!canRequestScore() || scoreBusy.value || scoreRefreshQueued) return
  const c = cursorCandle()
  if (!c?.time) return
  if (scoreAtTime(c.time) != null) return
  // один тихий пересчёт на (тикер, сигнал/модель, TF, последняя свеча) — иначе спам при скраббинге вне покрытия ряда
  const last = candles.value[candles.value.length - 1]?.time
  const modelKey = scoreModel.value?.id ?? activeTradeSignal()
  const key = `${selected.value}|${modelKey}|${chartInterval.value}|${last}`
  if (key === scoreRefreshKey) return
  scoreRefreshKey = key
  scoreRefreshQueued = true
  void refreshModelScore({ quiet: true }).finally(() => {
    scoreRefreshQueued = false
  })
}

function syncSimMessage() {
  if (!(simActive.value || replayMode.value)) return
  const c = cursorCandle()
  const px = c ? Number(c.close) : NaN
  const adv =
    modelAdvice.value.side !== "—" && modelAdvice.value.pct != null
      ? ` · модель ${modelAdvice.value.side} ${modelAdvice.value.pct}%`
      : modelAdvice.value.detail.includes("устарел")
        ? " · оценка недоступна"
        : ""
  message.value =
    `Симуляция ${selected.value} · бар ${replayIdx.value + 1}/${candles.value.length}` +
    (Number.isFinite(px) ? ` · ${px.toFixed(4)} ₽` : "") +
    adv
  if (modelAdvice.value.pct != null) {
    scoreNote.value = `Оценка ${selected.value}: ${modelAdvice.value.pct}% · бар ${replayIdx.value + 1}`
  } else if (scoreSeries.value.length) {
    scoreNote.value = `Нет свежей оценки на баре ${replayIdx.value + 1}`
  }
  maybeRefreshStaleScore()
  if (chartPane.value === "llm" || llmMode.value === "trade" || llmAssess.value) {
    scheduleLlmAssess()
  }
}

let scoreReqSeq = 0
async function refreshModelScore(opts?: { quiet?: boolean; force?: boolean }) {
  const tradeSignal = activeTradeSignal()
  const isFrontier = tradeSignal !== "alpha"
  const m = scoreModel.value
  if (!canRequestScore()) {
    scoreError.value = "Выберите модель с доступным сигналом"
    scoreNote.value = ""
    scoreSeries.value = []
    scoreRows.value = []
    return
  }
  if (scoreBusy.value && !opts?.force) {
    if (!opts?.quiet) message.value = "Оценка уже считается…"
    return
  }

  const seq = ++scoreReqSeq
  const reqTicker = selected.value.toUpperCase()
  const reqModel = m?.id ?? tradeSignal
  scoreBusy.value = true
  scoreError.value = ""
  try {
    const fromModel =
      m && Array.isArray(m.tickers) && m.tickers.length >= 2
        ? m.tickers.map((x) => String(x).toUpperCase())
        : []
    const tickers = (
      fromModel.length
        ? fromModel
        : [selected.value.toUpperCase(), ...watchList.value.map((t) => t.toUpperCase()), "SBER", "LKOH"]
    ).filter((v, i, a) => a.indexOf(v) === i)
    if (props.embedded && fromModel.length && !fromModel.includes(reqTicker)) {
      scoreRows.value = []
      scoreSeries.value = []
      scoreNote.value = ""
      scoreError.value = `${reqTicker} отсутствует в списке модели`
      return
    }
    if (!tickers.includes(reqTicker)) tickers.unshift(reqTicker)
    // Frontier PCA/models are fit on a fixed universe — don't pad with α-model tickers.
    const scoreTickers = isFrontier
      ? [selected.value.toUpperCase(), ...tickers].filter((v, i, a) => a.indexOf(v) === i).slice(0, 12)
      : tickers
    const scoreRequest = {
      tickers: scoreTickers,
      lookback_days: Math.max(400, TRAIN_SIM_LOOKBACK_DAYS + 60),
      series_ticker: reqTicker,
      series_limit: 12_000,
    }
    const res = props.embedded && m
      ? await api.scoreCatalogModel(m.id, scoreRequest)
      : await api.autoLiveScore({
        ...scoreRequest,
        model: models.selected?.path || models.selected?.id,
        signal: isFrontier ? tradeSignal : "alpha",
      })
    // ответ устарел (сменили тикер/модель или запустили новый расчёт) — не затираем актуальный ряд
    if (
      seq !== scoreReqSeq ||
      reqTicker !== selected.value.toUpperCase() ||
      reqModel !== (scoreModel.value?.id ?? tradeSignal)
    ) {
      return
    }
    const rows = Array.isArray(res.rows) ? res.rows : []
    scoreRows.value = rows.map((r) => ({
      ticker: String((r as { ticker?: string }).ticker || "").toUpperCase(),
      score: Number((r as { score?: number }).score),
      close: (r as { close?: number | null }).close ?? null,
      time: (r as { time?: number | null }).time ?? null,
    }))
    const rawSeries = Array.isArray(res.series) ? res.series : []
    scoreSeries.value = rawSeries
      .map((p) => ({
        time: Math.trunc(Number((p as { time?: number }).time)),
        score: Number((p as { score?: number }).score),
      }))
      .filter((p) => Number.isFinite(p.time) && Number.isFinite(p.score))
      .sort((a, b) => a.time - b.time)
    const hit = scoreRows.value.find((r) => r.ticker === selected.value.toUpperCase())
    if (simActive.value || replayMode.value) {
      syncSimMessage()
    } else if (hit) {
      scoreNote.value = `Оценка ${hit.ticker}: ${scoreLabel(hit.score)}`
      if (!opts?.quiet) {
        message.value = `${modelAdvice.value.label}: ${modelAdvice.value.detail}`
      }
    } else if (scoreSeries.value.length) {
      const last = scoreSeries.value[scoreSeries.value.length - 1]!
      scoreNote.value = `Оценка ${selected.value}: ${scoreLabel(last.score)} (ряд ${scoreSeries.value.length})`
    } else {
      scoreNote.value = `Считано ${scoreRows.value.length} тикеров — ${selected.value} нет в выборке модели`
    }
  } catch (e) {
    if (seq !== scoreReqSeq) return
    scoreError.value = e instanceof Error ? e.message : String(e)
    scoreRows.value = []
    scoreSeries.value = []
  } finally {
    if (seq === scoreReqSeq) scoreBusy.value = false
  }
}

function applyModelSide() {
  if (modelAdvice.value.side === "BUY") side.value = "buy"
  else if (modelAdvice.value.side === "SELL") side.value = "sell"
  message.value = modelAdvice.value.detail
}

const llmAdviceTone = computed(() => {
  const s = llmAssess.value?.side
  if (s === "BUY") return "buy" as const
  if (s === "SELL") return "sell" as const
  return "muted" as const
})

async function refreshLlmStatus() {
  try {
    const st = await api.llmStatus()
    llmStatusOk.value = Boolean(st.ok)
  } catch {
    llmStatusOk.value = false
  }
}

async function refreshLlmAssess(opts?: { quiet?: boolean }) {
  if (!selected.value) return
  const seq = ++llmReqSeq
  llmBusy.value = true
  if (!opts?.quiet) llmError.value = ""
  try {
    const c = cursorCandle()
    const alpha = selectedScore.value?.score
    const res = await api.llmAssess({
      ticker: selected.value,
      interval: llmIntervalForAssess(),
      price: c?.close ?? mid.value ?? null,
      alpha_score: alpha ?? null,
      bar_time: c?.time ?? null,
      mode: llmMode.value,
      provider: "auto", // chat LLM, heuristic fallback (news kept)
    })
    if (seq !== llmReqSeq) return
    if (!res.ok) {
      llmError.value = res.error || "LLM отказ"
      llmAssess.value = res
      return
    }
    llmAssess.value = res
    llmError.value = res.llm_error || ""
  } catch (e) {
    if (seq !== llmReqSeq) return
    llmError.value = e instanceof Error ? e.message : String(e)
    if (!opts?.quiet) llmAssess.value = null
  } finally {
    if (seq === llmReqSeq) llmBusy.value = false
  }
}

function scheduleLlmAssess() {
  if (llmDebounce) window.clearTimeout(llmDebounce)
  llmDebounce = window.setTimeout(() => {
    void refreshLlmAssess({ quiet: true })
  }, 600)
}

function applyLlmSide() {
  if (llmMode.value !== "trade") {
    message.value = "Режим советника — переключите на «Торговля» чтобы подставить сторону"
    return
  }
  const s = llmAssess.value?.side
  if (s === "BUY") side.value = "buy"
  else if (s === "SELL") side.value = "sell"
  else return
  message.value = `LLM → ${s}: ${llmAssess.value?.summary || ""}`
}

const equityLive = computed(() =>
  num(portfolio.value?.equity_rub ?? portfolio.value?.equity ?? portfolio.value?.total),
)
const cashFreeLive = computed(() =>
  num(
    portfolio.value?.cash_free_rub ??
      portfolio.value?.cash ??
      portfolio.value?.cash_rub ??
      portfolio.value?.free,
  ),
)
const simBookOn = computed(() => (simActive.value || replayMode.value) && simCash.value != null)

function simMarkPrice(ticker: string): number {
  const t = ticker.toUpperCase()
  if (t === selected.value.toUpperCase()) {
    const c = cursorCandle()
    const px = c ? Number(c.close) : NaN
    if (Number.isFinite(px) && px > 0) return px
  }
  const q = quotes.value[t] as { last?: number; bid?: number; ask?: number } | undefined
  const fromQ = Number(q?.last ?? q?.bid ?? q?.ask)
  if (Number.isFinite(fromQ) && fromQ > 0) return fromQ
  const row = scoreRows.value.find((r) => r.ticker === t)
  const fromS = Number(row?.close)
  if (Number.isFinite(fromS) && fromS > 0) return fromS
  const pos = simPositions.value[t]
  return pos?.avg && pos.avg > 0 ? pos.avg : 0
}

const simSecurities = computed(() => {
  let s = 0
  for (const [t, p] of Object.entries(simPositions.value)) {
    s += p.shares * simMarkPrice(t)
  }
  return s
})
const simDebt = computed(() => {
  let d = 0
  for (const p of Object.values(simPositions.value)) d += Number(p.debt || 0)
  return d
})
const simUnrealized = computed(() => {
  let u = 0
  for (const [t, p] of Object.entries(simPositions.value)) {
    u += p.shares * (simMarkPrice(t) - p.avg)
  }
  return u
})
const chartSimTrades = computed(() =>
  simTrades.value
    .filter((t) => t.ticker === selected.value.toUpperCase())
    .map((t) => ({
      time: t.time,
      side: t.side,
      ticker: t.ticker,
      price: t.price,
      delta: t.lots,
    })),
)
const equity = computed(() => {
  if (simBookOn.value && simCash.value != null) {
    // капитал = свободный кэш + рыночная стоимость − долг по плечу
    const eq = simCash.value + simSecurities.value - simDebt.value
    return Number.isFinite(eq) ? eq : simCash.value
  }
  return equityLive.value
})
const cashFree = computed(() => {
  if (simBookOn.value && simCash.value != null) return simCash.value
  return cashFreeLive.value
})
const cashTotal = computed(() =>
  simBookOn.value && simCash.value != null ? simCash.value : num(portfolio.value?.cash_rub ?? cashFree.value),
)
const cashLocked = computed(() =>
  simBookOn.value ? simDebt.value : num(portfolio.value?.cash_locked_rub) ?? 0,
)
const securities = computed(() =>
  simBookOn.value ? simSecurities.value : num(portfolio.value?.securities_value_rub) ?? 0,
)
const unrealized = computed(() =>
  simBookOn.value ? simUnrealized.value : num(portfolio.value?.unrealized_pl) ?? 0,
)

function resetSimBook() {
  simCash.value = null
  simPositions.value = {}
  simTrades.value = []
  simFloorBar.value = 4
}

function initSimBook() {
  const cash0 = cashFreeLive.value ?? cash.value ?? 1_000_000
  simCash.value = cash0
  const next: Record<string, { shares: number; avg: number; lot: number; debt: number }> = {}
  for (const p of positions.value) {
    const t = String(p.ticker || p.symbol || "").toUpperCase()
    const shares = Number(p.quantity ?? p.qty ?? p.shares ?? 0)
    const avg = Number(p.avg_price ?? p.average_price ?? p.price ?? 0)
    if (!t || !Number.isFinite(shares) || shares === 0) continue
    next[t] = {
      shares,
      avg: Number.isFinite(avg) && avg > 0 ? avg : 0,
      lot: simLotSize(t),
      debt: Number(p.debt_rub ?? 0) || 0,
    }
  }
  simPositions.value = next
  simTrades.value = []
  simFloorBar.value = 4
}

/** Сколько лотов можно продать в симуляции по тикеру. */
function simSellableLots(ticker: string): number {
  const t = ticker.toUpperCase()
  const pos = simPositions.value[t]
  if (!pos || pos.shares <= 0) return 0
  const lot = Math.max(1, pos.lot || simLotSize(t))
  return Math.floor(pos.shares / lot + 1e-9)
}

function simLotSize(ticker: string): number {
  const t = ticker.toUpperCase()
  const fromBuy = buyableMap.value.get(t)?.lot
  if (fromBuy && fromBuy > 0) return fromBuy
  const fromUni = universe.value.find((u) => String(u.ticker || "").toUpperCase() === t)
  const lot = Number(fromUni?.lot)
  return Number.isFinite(lot) && lot > 0 ? lot : 1
}

function applySimFill(
  side: "buy" | "sell",
  ticker: string,
  lots: number,
  lotSize: number,
  px: number,
  lev = 1,
) {
  const leverage = Math.max(1, Number(lev) || 1)
  let cash = simCash.value ?? 0
  const pos = {
    ...(simPositions.value[ticker] || { shares: 0, avg: px, lot: lotSize, debt: 0 }),
  }
  // Продажа всегда в лотах позиции (как при покупке), иначе ×плечо «ломает» остаток/долг.
  const lot = Math.max(1, side === "sell" ? pos.lot || lotSize : lotSize)
  const shares = lots * lot
  const notional = shares * px
  if (side === "buy") {
    const margin = notional / leverage
    const loan = notional - margin
    if (margin > cash + 1e-6) {
      throw new Error(
        `В симуляции при ×${leverage} нужно маржи ${fmtMoney(margin)} (полный объём ${fmtMoney(notional)}), свободно ${fmtMoney(cash)}`,
      )
    }
    const prevShares = Math.max(0, pos.shares)
    const ns = pos.shares + shares
    pos.avg =
      ns > 1e-9
        ? (prevShares * (pos.avg || px) + notional) / Math.max(ns, shares)
        : px
    pos.shares = ns
    pos.debt = (Number(pos.debt) || 0) + loan
    pos.lot = lot
    cash -= margin
  } else {
    const have = pos.shares
    const haveLots = Math.floor(have / lot + 1e-9)
    if (have <= 1e-9) {
      throw new Error(`В симуляции нет позиции ${ticker} — сначала купите`)
    }
    if (shares > have + 1e-9) {
      throw new Error(
        `В симуляции нельзя продать ${lots} лот (${shares} шт): есть ${haveLots} лот (${have} шт). Укажите лоты, не штуки.`,
      )
    }
    const frac = have > 1e-9 ? Math.min(1, shares / have) : 1
    const loanRelease = (Number(pos.debt) || 0) * frac
    pos.shares = have - shares
    pos.debt = Math.max(0, (Number(pos.debt) || 0) - loanRelease)
    if (pos.shares <= 1e-9) {
      pos.shares = 0
      pos.debt = 0
    }
    // Выручка минус погашение маржинального займа — иначе капитал «прыгает» только после продажи.
    cash += notional - loanRelease
  }
  const next = { ...simPositions.value }
  if (Math.abs(pos.shares) < 1e-9) delete next[ticker]
  else next[ticker] = { shares: pos.shares, avg: pos.avg, lot: pos.lot || lot, debt: pos.debt }
  simPositions.value = next
  simCash.value = cash

  const c = cursorCandle()
  const barIndex = replayIdx.value >= 0 ? replayIdx.value : Math.max(0, candles.value.length - 1)
  const time = Number(c?.time ?? candles.value[barIndex]?.time ?? 0)
  if (Number.isFinite(time) && time > 0) {
    simTrades.value = [
      ...simTrades.value,
      {
        time,
        side,
        ticker,
        price: px,
        lots,
        barIndex,
        leverage,
      },
    ]
    simFloorBar.value = Math.max(simFloorBar.value, barIndex)
  }
}
const buyingPower = computed(() => {
  if (simBookOn.value && simCash.value != null) {
    const lev = Math.max(1, Number(leverage.value) || 1)
    return simCash.value * lev
  }
  return num(portfolio.value?.buying_power)
})

const marginInfo = computed(() => {
  const m =
    (portfolio.value?.margin as Record<string, unknown> | undefined) ||
    margin.value ||
    (status.value?.margin as Record<string, unknown> | undefined) ||
    null
  return m
})
const maxImpliedLev = computed(() => num(marginInfo.value?.max_implied_leverage))
const medianDiscount = computed(() => num(marginInfo.value?.median_discount))
const marginN = computed(() => num(marginInfo.value?.n) ?? 0)

const discountCols = [
  { key: "ticker", label: "Тикер" },
  { key: "discount", label: "discountLong", align: "right" as const },
  { key: "haircut", label: "ГО %", align: "right" as const },
  { key: "lev", label: "Плечо ≈", align: "right" as const },
]

const discountRows = computed(() => {
  const instruments = (marginInfo.value?.instruments as Array<Record<string, unknown>>) || []
  const watch = new Set(watchList.value)
  const rows = instruments
    .filter((r) => !watch.size || watch.has(String(r.ticker || "").toUpperCase()))
    .map((r) => ({
      ticker: String(r.ticker || "—"),
      discount: Number(r.discount_long ?? 1),
      haircut: Number(r.haircut_pct ?? 100),
      lev: Number(r.implied_leverage ?? 1),
    }))
  if (rows.length) return rows
  return watchList.value.map((t) => ({
    ticker: t,
    discount: 1,
    haircut: 100,
    lev: 1,
  }))
})

const posCols = [
  { key: "ticker", label: "Тикер" },
  { key: "name", label: "Название" },
  { key: "qty", label: "Кол-во", align: "right" as const },
  { key: "price", label: "Цена", align: "right" as const },
  { key: "avg", label: "Средняя", align: "right" as const },
  { key: "value", label: "Стоимость ₽", align: "right" as const },
  { key: "debt", label: "Долг ₽", align: "right" as const },
  { key: "pnl", label: "P&L", align: "right" as const },
  { key: "weight", label: "Доля", align: "right" as const },
  { key: "act", label: "" },
]

const cashCols = [
  { key: "currency", label: "Валюта" },
  { key: "exchange", label: "Биржа" },
  { key: "free", label: "Свободно", align: "right" as const },
  { key: "locked", label: "Заблок.", align: "right" as const },
  { key: "total", label: "Всего", align: "right" as const },
  { key: "value", label: "В ₽", align: "right" as const },
]

const depoCols = [
  { key: "ticker", label: "Тикер" },
  { key: "board", label: "Режим" },
  { key: "exchange", label: "Биржа" },
  { key: "quantity", label: "Кол-во", align: "right" as const },
  { key: "type", label: "Тип" },
]

const orderCols = [
  { key: "time", label: "Время" },
  { key: "ticker", label: "Тикер" },
  { key: "side", label: "Сторона" },
  { key: "qty", label: "Кол-во", align: "right" as const },
  { key: "price", label: "Цена", align: "right" as const },
  { key: "status", label: "Статус" },
]

const posRows = computed(() => {
  if (simBookOn.value) {
    return Object.entries(simPositions.value).map(([ticker, p]) => {
      const mark = simMarkPrice(ticker)
      const value = p.shares * mark
      const pnl = p.shares * (mark - p.avg)
      const debt = Number(p.debt) || 0
      const lot = Math.max(1, p.lot || simLotSize(ticker))
      const lots = Math.floor(p.shares / lot + 1e-9)
      return {
        ticker,
        name: ticker,
        qty: `${lots} лот (${p.shares} шт)`,
        price: mark,
        avg: p.avg,
        value,
        debt,
        pnl,
        weight: "—",
        raw: p as unknown as Record<string, unknown>,
      }
    })
  }
  return positions.value.map((p) => ({
    ticker: String(p.ticker || p.symbol || "—"),
    name: String(p.display_name || p.ticker || "—"),
    qty: Number(p.quantity ?? p.qty ?? p.shares ?? 0),
    price: Number(p.current_price ?? p.price ?? 0),
    avg: Number(p.balance_price ?? p.avg_price ?? p.average_price ?? 0),
    value: Number(p.current_value_rub ?? p.value ?? 0),
    debt: Number(p.debt_rub ?? 0) || 0,
    pnl: Number(p.unrealized_pl ?? p.pnl ?? 0),
    weight: p.weight != null ? `${(Number(p.weight) * 100).toFixed(1)}%` : "—",
    raw: p,
  }))
})

const cashRows = computed(() =>
  cashBalances.value.map((c) => ({
    currency: String(c.currency || c.ticker || "—"),
    exchange: String(c.exchange || "—"),
    free: Number(c.free ?? c.quantity ?? 0),
    locked: Number(c.locked ?? 0),
    total: Number(c.quantity ?? 0),
    value: Number(c.value_rub ?? c.quantity ?? 0),
  })),
)

const depoRows = computed(() =>
  depoLimits.value.map((d) => ({
    ticker: String(d.ticker || "—"),
    board: String(d.board || "—"),
    exchange: String(d.exchange || "—"),
    quantity: Number(d.quantity ?? 0),
    type: String(d.instrument_type || "—"),
  })),
)

const orderRows = computed(() =>
  orders.value.map((o) => ({
    time: formatTime(o.time || o.ts || o.created_at),
    ticker: String(o.ticker || "—"),
    side: sideRu(String(o.side || "—")),
    qty: Number(o.quantity ?? o.qty ?? 0),
    price: Number(o.price ?? o.fill_price ?? 0),
    status: String(o.status || o.state || (o.ok ? "ok" : "—")),
  })),
)

const bottomTabs = computed(() => [
  { id: "positions" as const, label: `Позиции (${simBookOn.value ? Object.keys(simPositions.value).length : positions.value.length})` },
  { id: "orders" as const, label: `Заявки (${orders.value.length})` },
  { id: "cash" as const, label: "Кэш" },
])

function num(v: unknown): number | undefined {
  const n = Number(v)
  return Number.isFinite(n) ? n : undefined
}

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

function quoteLast(t: string) {
  const b = buyableMap.value.get(t.toUpperCase())
  if (b?.price) return b.price
  const q = quotes.value[t] as Record<string, unknown> | undefined
  return q?.last ?? q?.lastPrice ?? q?.price
}

async function loadBuyable(force = false) {
  const now = Date.now()
  if (!force && now - lastBuyableAt < 15_000) return
  lastBuyableAt = now
  try {
    const cashNow =
      cashFree.value ??
      buyingPower.value ??
      (connected.value ? undefined : cash.value)
    const res = await api.liveBuyable({
      cash: cashNow,
      limit: 120,
    })
    buyable.value = res.buyable || []
    buyableMeta.value = {
      cash: res.cash,
      n: res.n,
      sources: res.sources,
    }
    if (autoWatch.value && buyable.value.length && !autoWatchApplied.value) {
      const top = buyable.value.slice(0, 12).map((r) => r.ticker)
      watchInput.value = top.join(",")
      autoWatchApplied.value = true
      pickTicker(top[0], buyable.value[0])
    } else if (
      onlyAffordable.value &&
      buyable.value.length &&
      !buyable.value.some((r) => r.ticker === selected.value.toUpperCase())
    ) {
      pickTicker(buyable.value[0].ticker, buyable.value[0])
    }
  } catch (e) {
    // не блокируем desk — просто без фильтра
    console.warn("buyable", e)
  }
}

function sideRu(s: string) {
  const x = s.toLowerCase()
  if (x.includes("buy") || x === "1" || x === "long") return "покупка"
  if (x.includes("sell") || x === "2" || x === "short") return "продажа"
  return s
}

function formatTime(v: unknown) {
  if (v == null || v === "—") return "—"
  const n = Number(v)
  if (Number.isFinite(n) && n > 1e9) {
    const ms = n > 1e12 ? n : n * 1000
    return new Date(ms).toLocaleString("ru-RU")
  }
  return String(v)
}

function measureChart() {
  // тумблеры индикаторов над canvas ~36px — иначе ось времени обрезается
  const h = chartBox.value?.clientHeight
  if (h && h > 80) chartHeight.value = Math.max(160, Math.floor(h - 44))
}

const displayCandles = computed(() => {
  const all = candles.value
  if (!replayMode.value || replayIdx.value < 0) return all
  const end = Math.min(replayIdx.value + 1, all.length)
  return all.slice(0, Math.max(5, end))
})

const chartSource = ref("")

/** Окно симуляции модели: ТФ берём с графика (10м / 1ч / 4ч …). */
const TRAIN_SIM_LOOKBACK_DAYS = 180

function simLookbackDays(interval: number): number {
  if (interval <= 10) return TRAIN_SIM_LOOKBACK_DAYS
  if (interval <= 60) return Math.max(TRAIN_SIM_LOOKBACK_DAYS, 240)
  if (interval === 4) return Math.max(TRAIN_SIM_LOOKBACK_DAYS, 360)
  return Math.max(TRAIN_SIM_LOOKBACK_DAYS, 500)
}

async function loadChart(opts?: { quiet?: boolean; trainSim?: boolean }) {
  if (!selected.value) return
  try {
    if (opts?.trainSim) {
      const iv = chartInterval.value
      const lb = simLookbackDays(iv)
      // Локальный 10м → resample на выбранный ТФ; если пусто — ISS.
      let res = await api.ohlc(selected.value, 12_000, {
        interval: iv,
        fetch: false,
        lookback_days: lb,
      })
      if (!res.candles?.length) {
        res = await api.ohlc(selected.value, 8_000, {
          interval: iv,
          fetch: true,
          lookback_days: lb,
        })
      }
      candles.value = res.candles
      chartSource.value = `${res.source || "train"} · ${tfShortLabel(iv)} · ${lb}д`
    } else {
      const barLimit = chartInterval.value <= 10 ? 2500 : chartInterval.value <= 60 ? 2000 : 1500
      // Сначала локальный кэш — ISS часто зависает и оставляет «Нет свечей».
      let res = await api.ohlc(selected.value, barLimit, {
        interval: chartInterval.value,
        fetch: false,
        lookback_days: chartInterval.value <= 10 ? 90 : chartInterval.value <= 60 ? 180 : 400,
      })
      if (!res.candles?.length) {
        res = await api.ohlc(selected.value, barLimit, {
          interval: chartInterval.value,
          fetch: true,
        })
      }
      candles.value = res.candles
      chartSource.value = String(res.source || "")
    }
    if (replayMode.value) {
      const floor = Math.max(4, simFloorBar.value)
      replayIdx.value = Math.min(
        Math.max(floor, replayIdx.value >= 0 ? replayIdx.value : candles.value.length - 1),
        Math.max(floor, candles.value.length - 1),
      )
    }
  } catch (e) {
    if (opts?.quiet) return
    candles.value = []
    chartSource.value = ""
    if (!opts?.quiet) {
      error.value = e instanceof Error ? e.message : `Нет свечей для ${selected.value}`
    }
  }
}

/** Живой режим: подтягиваем новые свечи и пересчитываем оценку, если ряд отстал от графика. */
let liveTickBusy = false
let liveScoreKey = ""
async function liveChartTick() {
  if (liveTickBusy || simActive.value || replayMode.value || scoreBusy.value) return
  liveTickBusy = true
  try {
    await loadChart({ quiet: true })
    if (!canRequestScore()) return
    const lastCandle = Number(candles.value[candles.value.length - 1]?.time)
    const lastScore = scoreSeries.value[scoreSeries.value.length - 1]?.time
    if (
      Number.isFinite(lastCandle) &&
      (lastScore == null || lastCandle - lastScore > candleBarSec() * 2) &&
      liveScoreKey !== `${selected.value}|${lastCandle}`
    ) {
      liveScoreKey = `${selected.value}|${lastCandle}` // одна попытка на свечу (кэш фич на сервере может отставать)
      await refreshModelScore({ quiet: true })
    }
  } finally {
    liveTickBusy = false
  }
}

function stopSimPlay() {
  simPlaying.value = false
  if (simPlayTimer) {
    window.clearInterval(simPlayTimer)
    simPlayTimer = undefined
  }
}

/** Обрезать свечи по покрытию score-ряда — иначе ранние бары без оценки. */
function clipCandlesToScoreSeries() {
  const series = scoreSeries.value
  if (!series.length || !candles.value.length) return 0
  const t0 = series[0]!.time
  const t1 = series[series.length - 1]!.time
  const clipped = candles.value.filter((c) => {
    const t = Number(c.time)
    return Number.isFinite(t) && t >= t0 && t <= t1
  })
  if (clipped.length >= 50) {
    candles.value = clipped
    chartSource.value = `${chartSource.value.split("·")[0]?.trim() || "train"} · score-aligned ${clipped.length}`
  }
  return clipped.length
}

function firstScoredBarIndex(): number {
  const series = scoreSeries.value
  if (!series.length || !candles.value.length) return Math.min(80, candles.value.length - 1)
  const t0 = series[0]!.time
  const idx = candles.value.findIndex((c) => Number(c.time) >= t0 && scoreAtTime(c.time) != null)
  if (idx >= 0) return idx
  return Math.min(80, Math.max(0, candles.value.length - 1))
}

async function startSimulation() {
  if (simBusy.value) {
    message.value = simProgress.value || "Уже готовим симуляцию — подождите…"
    return
  }
  if (scoreBusy.value) {
    message.value = "Сначала дождитесь текущей оценки модели…"
    return
  }
  if (!canRequestScore()) {
    error.value = "Выберите модель с доступным сигналом"
    return
  }
  simBusy.value = true
  error.value = ""
  chartPane.value = "ohlc"
  // ТФ не сбрасываем: 10м / 1ч / 4ч — как выбрано на графике
  try {
    simProgress.value = `1/3 · График ${tfShortLabel(chartInterval.value)}…`
    message.value = simProgress.value
    try {
      await loadChart({ trainSim: true })
    } catch {
      /* loadChart sets empty */
    }
    if (!candles.value.length) {
      error.value = "Нет свечей для симуляции — смените ТФ или скачайте данные в Лаборатории"
      message.value = ""
      return
    }
    simProgress.value = "2/3 · Считаем оценки (до ~1 мин)…"
    message.value = simProgress.value
    await refreshModelScore({ quiet: true, force: true })
    if (!scoreSeries.value.length) {
      error.value =
        scoreError.value ||
        "Не удалось построить оценки. Проверьте данные в Лаборатории и нажмите ещё раз."
      message.value = ""
      return
    }
    simProgress.value = "3/3 · Запуск книги симуляции…"
    message.value = simProgress.value
    clipCandlesToScoreSeries()
    initSimBook()
    simActive.value = true
    replayMode.value = true
    replayIdx.value = firstScoredBarIndex()
    syncSimMessage()
    message.value =
      `Симуляция · ${tfShortLabel(chartInterval.value)} · ${candles.value.length} баров · оценки ${scoreSeries.value.length}. ` +
      `Капитал = кэш + бумаги − долг плеча.`
    void refreshLlmAssess({ quiet: true })
  } finally {
    simBusy.value = false
    simProgress.value = ""
  }
}

async function stopSimulation() {
  stopSimPlay()
  simActive.value = false
  replayMode.value = false
  replayIdx.value = -1
  resetSimBook()
  message.value = "Симуляция остановлена — снова живой счёт"
  await loadChart({ quiet: true })
}

function ensureSim() {
  if (!candles.value.length) return false
  if (!replayMode.value) {
    replayMode.value = true
    simActive.value = true
    if (replayIdx.value < 0) {
      replayIdx.value = Math.max(20, Math.floor(candles.value.length * 0.4))
    }
    if (scoreModel.value && !scoreSeries.value.length) {
      void refreshModelScore({ quiet: true })
    }
  }
  return true
}

function jumpToBar(idx: number) {
  if (!ensureSim()) return
  const floor = Math.max(4, simFloorBar.value)
  const next = Math.max(floor, Math.min(candles.value.length - 1, Math.floor(idx)))
  if (next === replayIdx.value) {
    syncSimMessage()
    return
  }
  replayIdx.value = next
  syncSimMessage()
}

function stepReplay(delta: number) {
  if (!ensureSim()) return
  jumpToBar(replayIdx.value + delta)
}

function toggleSimPlay() {
  if (!ensureSim()) return
  if (simPlaying.value) {
    stopSimPlay()
    message.value = "Пауза симуляции"
    return
  }
  simPlaying.value = true
  message.value = "Воспроизведение симуляции…"
  simPlayTimer = window.setInterval(() => {
    if (replayIdx.value >= candles.value.length - 1) {
      stopSimPlay()
      message.value = "Симуляция дошла до конца истории"
      return
    }
    jumpToBar(replayIdx.value + 1)
  }, 350)
}

/** Слайдер: перемотка истории — реагирует на каждый input */
function onScrubInput(e: Event) {
  const v = Number((e.target as HTMLInputElement).value)
  jumpToBar(v)
}

function onScrubChange(e: Event) {
  const v = Number((e.target as HTMLInputElement).value)
  jumpToBar(v)
}

function onChartKey(e: KeyboardEvent) {
  if (e.key === "Escape") {
    closeChartMenu()
    return
  }
  if (!replayMode.value && !simActive.value) return
  const tag = (e.target as HTMLElement | null)?.tagName
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return
  const shift = e.shiftKey
  const ctrl = e.ctrlKey || e.metaKey
  const step = ctrl ? 50 : shift ? 10 : 1
  if (e.key === "ArrowLeft" || e.key === "PageUp") {
    e.preventDefault()
    stepReplay(-step)
  } else if (e.key === "ArrowRight" || e.key === "PageDown") {
    e.preventDefault()
    stepReplay(step)
  } else if (e.key === "Home") {
    e.preventDefault()
    jumpToBar(4)
  } else if (e.key === "End") {
    e.preventDefault()
    jumpToBar(candles.value.length - 1)
  }
}

function applyPortfolio(p: Record<string, unknown> | null) {
  portfolio.value = p
  if (!p) {
    positions.value = []
    cashBalances.value = []
    depoLimits.value = []
    return
  }
  const pos = p.positions
  positions.value = Array.isArray(pos) ? (pos as Array<Record<string, unknown>>) : []
  const cashBal = p.cash_balances
  cashBalances.value = Array.isArray(cashBal) ? (cashBal as Array<Record<string, unknown>>) : []
  const depo = p.depo_limits
  depoLimits.value = Array.isArray(depo) ? (depo as Array<Record<string, unknown>>) : []
  if (p.margin && typeof p.margin === "object") {
    margin.value = p.margin as Record<string, unknown>
  }
}

let refreshInFlight = false
async function refresh() {
  if (refreshInFlight || document.hidden) return
  refreshInFlight = true
  try {
    status.value = await api.liveStatus()
    if (status.value?.trading_mode === "real" || status.value?.trading_mode === "virtual") {
      mode.value = status.value.trading_mode as "real" | "virtual"
    }
    if (!status.value?.connected) {
      applyPortfolio(null)
      orders.value = []
      books.value = {}
      return
    }
    // margin уже в status — не дёргаем /live/margin на каждом тике
    if (status.value?.margin) margin.value = status.value.margin as Record<string, unknown>
    const [p, pos, ord, ob] = await Promise.all([
      api.livePortfolio().catch(() => null),
      api.livePositions().catch(() => []),
      api.liveOrders().catch(() => []),
      api.liveOrderbook().catch(() => ({})),
    ])
    if (p) {
      applyPortfolio(p as Record<string, unknown>)
    } else if (Array.isArray(pos)) {
      positions.value = pos as Array<Record<string, unknown>>
    }
    orders.value = Array.isArray(ord) ? (ord as Array<Record<string, unknown>>) : []
    const booksRaw = (ob as { books?: Record<string, unknown> }).books || {}
    const quotesRaw = (ob as { quotes?: Record<string, unknown> }).quotes || {}
    books.value = booksRaw
    quotes.value = quotesRaw
    await loadBuyable()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    refreshInFlight = false
  }
}

async function refreshDiscounts() {
  try {
    const res = await api.liveDiscountsRefresh()
    if (res.margin) margin.value = res.margin as Record<string, unknown>
    else margin.value = await api.liveMargin(watchList.value.join(","))
    message.value = `Дисконты обновлены · ${marginN.value} инстр.`
    bottomTab.value = "positions"
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  }
}

async function doConnect() {
  error.value = ""
  message.value = ""
  if (mode.value === "real" && !confirmReal.value) {
    confirmReal.value = true
    return
  }
  confirmReal.value = false
  busy.value = true
  try {
    const st = await api.liveConnect({
      trading_mode: mode.value,
      virtual_cash: mode.value === "virtual" ? cash.value : undefined,
      watch_tickers: watchList.value,
    })
    status.value = st
    if (st.portfolio && typeof st.portfolio === "object") {
      applyPortfolio(st.portfolio as Record<string, unknown>)
    }
    message.value =
      mode.value === "real"
        ? `Подключён реальный БКС · кэш ${fmtMoney(num(st.cash) ?? cashFree.value)}`
        : `Виртуальный счёт · кэш ${fmtMoney(cash.value)}`
    showSession.value = false
    await refresh()
    await loadChart()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = false
  }
}

async function doDisconnect() {
  error.value = ""
  try {
    await api.liveDisconnect()
    await refresh()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  }
}

async function resubscribe() {
  if (!connected.value || !watchList.value.length) return
  try {
    await api.liveSubscribe(watchList.value)
    message.value = `Подписка: ${watchList.value.join(", ")}`
    await refresh()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  }
}

async function place() {
  error.value = ""
  message.value = ""
  if (!connected.value && !(simActive.value || replayMode.value)) {
    error.value = "Сначала подключите счёт"
    return
  }
  busy.value = true
  try {
    const lots = orderLots.value
    const shares = orderShares.value
    // В симуляции — сделка по цене текущего бара, капитал пересчитывается сразу.
    if (simActive.value || replayMode.value) {
      if (simCash.value == null) initSimBook()
      const c = cursorCandle()
      const px = c ? Number(c.close) : NaN
      if (!Number.isFinite(px) || px <= 0) {
        error.value = "Нет цены бара — подвиньте ползунок симуляции"
        return
      }
      const t = selected.value.toUpperCase()
      const existing = simPositions.value[t]
      // На продаже — размер лота из позиции (с плечом он уже зафиксирован при покупке)
      const lotSize =
        side.value === "sell"
          ? Math.max(1, existing?.lot || simLotSize(selected.value))
          : simLotSize(selected.value)
      const lev = Math.max(1, Number(leverage.value) || 1)
      if (side.value === "sell") {
        const avail = simSellableLots(selected.value)
        if (avail <= 0) {
          error.value = `Нет позиции ${selected.value} в симуляции — сначала купите`
          return
        }
        if (lots > avail) {
          error.value = `К продаже доступно ${avail} лот(ов), в заявке ${lots}`
          return
        }
      }
      applySimFill(side.value, t, lots, lotSize, px, side.value === "buy" ? lev : 1)
      const notional = lots * lotSize * px
      const margin = notional / lev
      const posAfter = simPositions.value[t]
      message.value =
        `Симуляция: ${side.value === "buy" ? "покупка" : "продажа"} ${selected.value}` +
        ` · ${lots} лот (${lots * lotSize} шт) · ${px.toFixed(4)} ₽` +
        (lev > 1 && side.value === "buy"
          ? ` · ×${lev} · маржа ${fmtMoney(margin)} · долг ${fmtMoney(simDebt.value)}`
          : "") +
        (side.value === "sell"
          ? ` · долг ${fmtMoney(simDebt.value)}` +
            (posAfter
              ? ` · остаток ${Math.floor((posAfter.shares || 0) / lotSize)} лот`
              : " · позиция закрыта")
          : "") +
        ` · капитал ${fmtMoney(equity.value)} · кэш ${fmtMoney(simCash.value)}`
      bottomTab.value = "positions"
      syncSimMessage()
      return
    }
    if (side.value === "buy" && selectedBuyable.value) {
      const need = selectedBuyable.value.lot_cost * lots
      const have = cashFree.value ?? buyableMeta.value.cash ?? 0
      if (need > have + 1e-6) {
        error.value = `Нужно ${fmtMoney(need)} за ${lots} лот(а) (${selectedBuyable.value.lot} шт × ${fmt(selectedBuyable.value.price, 2)}₽), кэш ${fmtMoney(have)}`
        return
      }
    }
    await api.livePlaceOrder({
      ticker: selected.value,
      side: side.value,
      quantity: lots, // BCS orderQuantity в лотах
      order_type: orderType.value,
      price: orderType.value === "limit" ? (limitPrice.value ?? null) : null,
      stop_loss: stopLoss.value || null,
      take_profit: takeProfit.value || null,
      leverage: leverage.value > 1 ? leverage.value : null,
    })
    const levNote = leverage.value > 1 ? ` · x${leverage.value}` : ""
    const br =
      stopLoss.value || takeProfit.value
        ? ` · SL ${stopLoss.value ?? "—"} / TP ${takeProfit.value ?? "—"}`
        : ""
    message.value = `${side.value === "buy" ? "Покупка" : "Продажа"} ${selected.value}: ${lots} лот (${shares} шт)${levNote}${br}`
    bottomTab.value = "orders"
    await refresh()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = false
  }
}

async function closePos(ticker: string) {
  error.value = ""
  try {
    const t = ticker.toUpperCase()
    // Симуляция: закрываем локальную книгу (с погашением долга плеча), не BCS API
    if (simBookOn.value) {
      const pos = simPositions.value[t]
      if (!pos || pos.shares <= 0) {
        error.value = `Нет позиции ${t} в симуляции`
        return
      }
      const lot = Math.max(1, pos.lot || simLotSize(t))
      const lots = Math.max(1, Math.floor(pos.shares / lot + 1e-9))
      const c = cursorCandle()
      const px = c ? Number(c.close) : simMarkPrice(t)
      if (!Number.isFinite(px) || px <= 0) {
        error.value = "Нет цены для закрытия — подвиньте ползунок симуляции"
        return
      }
      applySimFill("sell", t, lots, lot, px, 1)
      message.value = `Симуляция: закрыта ${t} · ${lots} лот · долг погашен · капитал ${fmtMoney(equity.value)}`
      bottomTab.value = "positions"
      syncSimMessage()
      return
    }
    await api.liveClosePosition({ ticker: t })
    message.value = `Позиция ${t} закрыта`
    bottomTab.value = "positions"
    await refresh()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  }
}

async function resetVirtual() {
  try {
    await api.liveResetVirtual(cash.value)
    message.value = "Виртуальный кэш сброшен"
    await refresh()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  }
}

function pickTicker(t: string, row?: (typeof buyable.value)[number] | null) {
  selected.value = t.toUpperCase()
  if (!watchList.value.includes(selected.value)) {
    watchInput.value = [...watchList.value, selected.value].join(",")
  }
  const info = row || buyableMap.value.get(selected.value)
  if (info) {
    // BCS Trade API: orderQuantity в лотах → минимум 1 лот
    qty.value = 1
  }
}

function fillFromBook(price: number, bookSide: "bid" | "ask") {
  orderType.value = "limit"
  limitPrice.value = Number(price)
  side.value = bookSide === "ask" ? "buy" : "sell"
  mobileTab.value = "trade"
}

/** Клик по графику — меню купить/продать по цене (без автообновления графика) */
function onChartBarClick(ev: ChartBarClick) {
  const idx = ev.barIndex >= 0 ? ev.barIndex : ev.logicalIndex
  ignoreMenuClose = true
  chartMenu.value = {
    x: Math.min(window.innerWidth - 200, Math.max(8, ev.clientX)),
    y: Math.min(window.innerHeight - 180, Math.max(8, ev.clientY)),
    price: Number(ev.price),
    time: ev.time,
    barIndex: idx,
  }
  queueMicrotask(() => {
    ignoreMenuClose = false
  })
}

let ignoreMenuClose = false
function closeChartMenu() {
  if (ignoreMenuClose) return
  chartMenu.value = null
}

function onWindowClick() {
  closeChartMenu()
}

function menuSetCursor() {
  const m = chartMenu.value
  if (!m) return
  jumpToBar(m.barIndex)
  message.value = `Курсор → бар ${m.barIndex + 1}/${candles.value.length} · ${fmt(m.price, 4)}`
  closeChartMenu()
}

function menuTrade(sideWanted: "buy" | "sell") {
  const m = chartMenu.value
  if (!m) return
  side.value = sideWanted
  orderType.value = "limit"
  limitPrice.value = Number(m.price)
  if (simActive.value || replayMode.value) {
    jumpToBar(m.barIndex)
  }
  mobileTab.value = "trade"
  message.value = `${sideWanted === "buy" ? "Покупка" : "Продажа"} лимит ${fmt(m.price, 4)} · ${selected.value}`
  closeChartMenu()
}

watch(chartInterval, () => {
  if (simActive.value || replayMode.value) {
    // смена ТФ в симуляции ломает выравнивание оценок — останавливаем
    void stopSimulation()
    return
  }
  void loadChart()
})

watch(replayMode, (on) => {
  if (on) {
    if (replayIdx.value < 0) {
      replayIdx.value = Math.max(20, Math.floor(candles.value.length * 0.4))
    }
    simActive.value = true
  } else {
    simActive.value = false
  }
})

watch(mobileTab, (t) => {
  if (t === "chart") requestAnimationFrame(measureChart)
})

watch(onlyAffordable, () => {
  if (onlyAffordable.value) void loadBuyable(true)
})
watch(autoWatch, (on) => {
  if (on) {
    autoWatchApplied.value = false
    void loadBuyable(true)
  }
})

watch(tickerSearch, () => scheduleUniverse())

async function loadLabQuality() {
  try {
    labQuality.value = await api.labQuality()
  } catch {
    labQuality.value = null
  }
}

function applyAlgoDefaults() {
  if (props.algo === "llm") {
    if (!LLM_OK_INTERVALS.has(chartInterval.value)) chartInterval.value = 30
    chartPane.value = "llm"
    void refreshLlmAssess({ quiet: true })
  } else {
    if (chartPane.value === "llm") chartPane.value = "ohlc"
    if (isModelAlgo.value && canRequestScore()) void refreshModelScore({ quiet: true })
  }
}

async function applyPlatformPrefs() {
  try {
    const p = await api.platformPrefs()
    if (Array.isArray(p.watch_tickers) && p.watch_tickers.length) {
      watchInput.value = p.watch_tickers.join(",")
      if (!p.watch_tickers.includes(selected.value.toUpperCase())) {
        selected.value = String(p.watch_tickers[0]).toUpperCase()
      }
    }
    if (Number(p.virtual_cash) > 0) cash.value = Number(p.virtual_cash)
    if (Number(p.default_leverage) >= 1) leverage.value = Math.round(Number(p.default_leverage))
    if (Number(p.order_qty_lots) >= 1) qty.value = Math.round(Number(p.order_qty_lots))
  } catch {
    /* keep defaults */
  }
}

function onFocusTicker(ev: Event) {
  const t = String((ev as CustomEvent).detail || "").toUpperCase()
  if (!t) return
  pickTicker(t)
}

onMounted(async () => {
  try {
    tickersAll.value = await api.listTickers()
  } catch {
    /* empty */
  }
  if (!props.embedded) await models.load().catch(() => undefined)
  await applyPlatformPrefs()
  try {
    const focus = localStorage.getItem("traider_focus_ticker")
    if (focus) selected.value = focus.toUpperCase()
  } catch {
    /* ignore */
  }
  window.addEventListener("traider-focus-ticker", onFocusTicker)
  await refresh()
  await Promise.all([
    loadBuyable(true),
    loadUniverse(false),
    isModelAlgo.value && !props.embedded ? loadLabQuality() : Promise.resolve(),
    isLlmAlgo.value ? refreshLlmStatus() : Promise.resolve(),
  ])
  applyAlgoDefaults()
  await loadChart()
  if (isModelAlgo.value && canRequestScore()) void refreshModelScore({ quiet: true })
  if (
    props.algo === "all" &&
    labQuality.value?.charts?.fold_rets?.length &&
    !candles.value.length
  ) {
    chartPane.value = "train"
  }
  requestAnimationFrame(measureChart)
  window.addEventListener("click", closeChartMenu)
  if (chartBox.value && typeof ResizeObserver !== "undefined") {
    ro = new ResizeObserver(() => measureChart())
    ro.observe(chartBox.value)
  }
  timer = window.setInterval(() => {
    if (connected.value && !simBusy.value) void refresh()
  }, 4000)
  chartTimer = window.setInterval(() => void liveChartTick(), 20_000)
  window.addEventListener("keydown", onChartKey)
  window.addEventListener("click", onWindowClick)
})

watch(
  () => props.algo,
  () => {
    applyAlgoDefaults()
    void loadChart({ quiet: true })
  },
)

watch(chartPane, (p) => {
  requestAnimationFrame(measureChart)
  if (p === "llm") void refreshLlmAssess()
})

watch(llmMode, () => {
  if (chartPane.value === "llm" || llmAssess.value) void refreshLlmAssess({ quiet: true })
})

watch(selected, async () => {
  scoreSeries.value = []
  llmAssess.value = null
  const inSim = simActive.value || replayMode.value
  try {
    if (inSim) {
      message.value = `Симуляция: грузим ${selected.value}…`
      await loadChart({ trainSim: true, quiet: true })
      if (!candles.value.length) {
        error.value = `Нет истории для ${selected.value} — выберите другую акцию`
        return
      }
      if (isModelAlgo.value && canRequestScore()) {
        await refreshModelScore({ quiet: true, force: true })
      }
      if (scoreSeries.value.length) clipCandlesToScoreSeries()
      const floor = Math.max(4, simFloorBar.value)
      const prefer = firstScoredBarIndex()
      replayIdx.value = Math.min(
        Math.max(floor, prefer),
        Math.max(floor, candles.value.length - 1),
      )
      syncSimMessage()
      message.value = `Симуляция · ${selected.value} · капитал ${fmtMoney(equity.value)} (позиции сохранены)`
    } else {
      await loadChart({ quiet: true })
      if (isModelAlgo.value && canRequestScore()) void refreshModelScore({ quiet: true })
    }
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  }
  if (isLlmAlgo.value && (chartPane.value === "llm" || props.algo === "llm")) {
    void refreshLlmAssess({ quiet: true })
  }
})

watch(
  () => scoreModel.value?.id,
  () => {
    ++scoreReqSeq
    scoreBusy.value = false
    scoreSeries.value = []
    scoreRows.value = []
    scoreError.value = ""
    scoreNote.value = ""
    if (canRequestScore()) void refreshModelScore({ quiet: true })
  },
)

watch(replayIdx, () => {
  if (simActive.value || replayMode.value) syncSimMessage()
})

onBeforeUnmount(() => {
  stopSimPlay()
  if (timer) window.clearInterval(timer)
  if (chartTimer) window.clearInterval(chartTimer)
  if (universeTimer != null) window.clearTimeout(universeTimer)
  if (llmDebounce) window.clearTimeout(llmDebounce)
  ro?.disconnect()
  window.removeEventListener("keydown", onChartKey)
  window.removeEventListener("click", closeChartMenu)
  window.removeEventListener("click", onWindowClick)
  window.removeEventListener("traider-focus-ticker", onFocusTicker)
})
</script>

<template>
  <div class="flex h-full min-h-0 flex-col gap-2">
    <!-- Session / connection (compact when Trade owns connect) -->
    <Panel class="shrink-0" body-class="!p-2 sm:!p-2.5" :data-algo="props.algo">
      <div class="flex flex-wrap items-center gap-2">
        <div class="flex min-w-0 flex-1 flex-wrap items-center gap-1.5">
          <Badge :variant="connected ? 'success' : 'outline'">
            {{ connected ? modeLabel : 'офлайн' }}
          </Badge>
          <span v-if="message" class="truncate text-[11px] text-primary">{{ message }}</span>
          <span v-else-if="error" class="truncate text-[11px] text-destructive">{{ error }}</span>
        </div>
        <div class="flex flex-wrap items-center gap-1.5">
          <Button v-if="!embedded" variant="ghost" size="sm" @click="showSession = !showSession">
            {{ showSession ? 'Скрыть сессию' : 'Сессия' }}
          </Button>
          <template v-if="!embedded">
            <Button v-if="!connected" size="sm" :disabled="busy" @click="doConnect">
              <Link2 class="h-3.5 w-3.5" /> Подключить
            </Button>
            <Button v-else variant="outline" size="sm" @click="doDisconnect">
              <Link2Off class="h-3.5 w-3.5" /> Откл.
            </Button>
          </template>
          <Button
            v-if="connected && tradingMode === 'virtual'"
            variant="ghost"
            size="sm"
            title="Сбросить вирт. счёт"
            @click="resetVirtual"
          >
            <RotateCcw class="h-3.5 w-3.5" />
          </Button>
          <Button variant="ghost" size="icon" title="Обновить" @click="refresh">
            <RefreshCw class="h-4 w-4" />
          </Button>
        </div>
      </div>

      <div
        v-if="!embedded && (showSession || !connected)"
        class="mt-2 grid gap-2 border-t border-border pt-2 sm:grid-cols-3"
      >
        <label class="text-[10px] uppercase tracking-wide text-muted-foreground">
          Режим
          <select
            v-model="mode"
            class="mt-1 flex h-8 w-full rounded-md border border-input bg-muted/30 px-2 text-sm"
            :disabled="connected"
          >
            <option value="virtual">виртуальный</option>
            <option value="real">реальный БКС</option>
          </select>
        </label>
        <label class="text-[10px] uppercase tracking-wide text-muted-foreground">
          {{ mode === "real" ? "Кэш BCS ₽" : "Вирт. кэш ₽" }}
          <Input
            v-if="mode === 'virtual'"
            v-model.number="cash"
            type="number"
            class="mt-1"
            :disabled="connected"
          />
          <Input
            v-else
            :model-value="cashFree ?? ''"
            type="text"
            class="mt-1"
            disabled
            placeholder="после подключения"
          />
        </label>
        <p class="text-[11px] text-muted-foreground sm:col-span-2">
          Бумаги: вкладка «Акции» · {{ watchList.length }} шт.
        </p>
      </div>
      <p v-if="!embedded && !tokenOk && mode === 'real'" class="mt-2 text-[11px] text-warn">
        Токен БКС не задан — откройте Настройки.
      </p>
      <p v-if="status?.detail && showSession && !embedded" class="mt-1 text-[11px] text-muted-foreground">
        {{ status.detail }}
      </p>
    </Panel>

    <!-- Compact account strip -->
    <div class="desk-strip shrink-0">
      <div class="min-w-[7.5rem] flex-1 px-3 py-2">
        <Stat :label="simBookOn ? 'Капитал (симул.)' : 'Капитал'" :value="fmtMoney(equity)" />
      </div>
      <div class="min-w-[7.5rem] flex-1 px-3 py-2">
        <Stat label="Кэш" :value="fmtMoney(cashFree)" tone="buy" />
      </div>
      <div v-if="simBookOn && (simDebt ?? 0) > 0" class="min-w-[7.5rem] flex-1 px-3 py-2">
        <Stat label="Долг плеча" :value="fmtMoney(simDebt)" tone="sell" />
      </div>
      <div class="min-w-[7.5rem] flex-1 px-3 py-2">
        <Stat
          label="P&L"
          :value="fmtMoney(unrealized)"
          :tone="(unrealized ?? 0) >= 0 ? 'buy' : 'sell'"
        />
      </div>
      <template v-if="!embedded">
        <div class="hidden min-w-[7.5rem] flex-1 px-3 py-2 sm:block">
          <Stat label="Бумаги" :value="fmtMoney(securities)" />
        </div>
        <div class="min-w-[7.5rem] flex-1 px-3 py-2">
          <Stat
            label="Покуп. сила"
            :value="buyingPower != null ? fmtMoney(buyingPower) : '—'"
          />
        </div>
      </template>
    </div>

    <!-- Mobile tabs -->
    <div class="flex shrink-0 gap-1 lg:hidden">
      <button
        type="button"
        class="desk-tab flex-1"
        :class="mobileTab === 'chart' ? 'desk-tab-active' : ''"
        @click="mobileTab = 'chart'"
      >
        График
      </button>
      <button
        type="button"
        class="desk-tab flex-1"
        :class="mobileTab === 'trade' ? 'desk-tab-active' : ''"
        @click="mobileTab = 'trade'"
      >
        Стакан / заявка
      </button>
      <button
        type="button"
        class="desk-tab flex-1"
        :class="mobileTab === 'account' ? 'desk-tab-active' : ''"
        @click="mobileTab = 'account'"
      >
        Счёт
      </button>
    </div>

    <!-- Trading workspace -->
    <div
      class="grid min-h-0 flex-1 gap-2"
      :class="[
        mobileTab === 'account' ? 'hidden lg:grid' : '',
        'lg:grid-cols-[168px_minmax(0,1fr)_360px] xl:grid-cols-[180px_minmax(0,1fr)_380px]',
      ]"
    >
      <!-- Watchlist -->
      <Panel title="Список" class="hidden min-h-0 lg:flex" body-class="!p-1.5 overflow-auto">
        <Input
          v-model="tickerSearch"
          class="mb-1.5 h-8 text-xs"
          placeholder="Поиск BCS / TQBR…"
          @update:model-value="scheduleUniverse"
        />
        <button
          v-for="t in filteredWatch"
          :key="t"
          type="button"
          class="mb-0.5 flex w-full items-center justify-between rounded px-2 py-1.5 text-left text-xs hover:bg-muted/50"
          :class="selected === t ? 'bg-primary/15 text-primary' : ''"
          @click="pickTicker(t)"
        >
          <span class="font-semibold tracking-wide">{{ t }}</span>
          <span class="desk-num text-[10px] text-muted-foreground">{{ fmt(quoteLast(t), 2) }}</span>
        </button>
        <p
          v-if="onlyAffordable && !filteredWatch.length"
          class="px-2 py-3 text-[11px] text-muted-foreground"
        >
          Нет тикеров на кэш {{ fmtMoney(buyableMeta.cash ?? cashFree) }}
        </p>
        <div class="mt-2 border-t border-border pt-2">
          <p v-if="universeError" class="px-1 pb-1 text-[10px] text-warn">{{ universeError }}</p>
          <p
            v-if="!universeBusy && !universe.length && !onlyAffordable"
            class="px-2 py-3 text-[11px] text-muted-foreground"
          >
            Нет бумаг — откройте вкладку «Акции»
          </p>
          <button
            v-for="t in filteredDataTickers"
            :key="'d-' + t.ticker"
            type="button"
            class="mb-0.5 flex w-full items-center justify-between gap-1 rounded px-2 py-1 text-left text-[11px] text-muted-foreground hover:bg-muted/40 hover:text-foreground"
            @click="pickTicker(t.ticker, t.row)"
          >
            <span class="truncate font-medium">{{ t.label }}</span>
            <span v-if="t.hint" class="desk-num shrink-0 text-[10px] opacity-70">{{ t.hint }}</span>
          </button>
        </div>
      </Panel>

      <!-- Chart -->
      <Panel
        :title="
          chartPane === 'train'
            ? 'График · обучение WF'
            : chartPane === 'llm'
              ? `LLM · ${selected}`
              : `График · ${selected}`
        "
        class="min-h-0"
        :class="mobileTab === 'chart' ? 'flex min-h-[280px]' : 'hidden lg:flex'"
        body-class="!p-1.5 flex min-h-0 flex-col"
        data-testid="live-chart-panel"
      >
        <div class="mb-1.5 flex flex-wrap items-center gap-1">
          <button
            type="button"
            class="rounded border px-2 py-0.5 text-[11px] font-semibold"
            :class="
              chartPane === 'ohlc'
                ? 'border-primary bg-primary/10 text-primary'
                : 'border-border text-muted-foreground'
            "
            data-testid="chart-pane-ohlc"
            @click="chartPane = 'ohlc'"
          >
            Свечи
          </button>
          <button
            v-if="isModelAlgo && !embedded"
            type="button"
            class="rounded border px-2 py-0.5 text-[11px] font-semibold"
            :class="
              chartPane === 'train'
                ? 'border-primary bg-primary/10 text-primary'
                : 'border-border text-muted-foreground'
            "
            data-testid="chart-pane-train"
            @click="chartPane = 'train'"
          >
            Обучение
          </button>
          <button
            v-if="isLlmAlgo"
            type="button"
            class="rounded border px-2 py-0.5 text-[11px] font-semibold"
            :class="
              chartPane === 'llm'
                ? 'border-primary bg-primary/10 text-primary'
                : 'border-border text-muted-foreground'
            "
            data-testid="chart-pane-llm"
            @click="chartPane = 'llm'"
          >
            LLM
          </button>
          <span class="mx-1 h-4 w-px bg-border" />
          <template v-if="chartPane === 'ohlc'">
          <button
            v-for="tf in chartTimeframes"
            :key="tf.interval"
            type="button"
            class="rounded border px-2 py-0.5 text-[11px] font-semibold"
            :class="
              chartInterval === tf.interval
                ? 'border-primary bg-primary/10 text-primary'
                : 'border-border text-muted-foreground'
            "
            :title="tf.label"
            @click="chartInterval = tf.interval"
          >
            {{ tfShortLabel(tf.interval) }}
          </button>
          <span class="mx-1 h-4 w-px bg-border" />
          <Button
            v-if="isModelAlgo && !simActive"
            size="sm"
            :disabled="!candles.length || simBusy || scoreBusy"
            :title="simBusy ? simProgress : 'Прокрутка истории с оценками и локальным портфелем'"
            @click="startSimulation"
          >
            {{ simBusy ? (simProgress || 'Готовим…') : 'Проиграть историю' }}
          </Button>
          <template v-else-if="isModelAlgo && simActive">
            <Button size="sm" variant="outline" :disabled="simBusy" @click="stopSimulation">Стоп</Button>
            <Button size="sm" :variant="simPlaying ? 'secondary' : 'default'" @click="toggleSimPlay">
              {{ simPlaying ? 'Пауза' : '▶ Играть' }}
            </Button>
            <Badge v-if="simBookOn" variant="outline" class="normal-case tracking-normal">
              симул. {{ fmtMoney(equity) }}
            </Badge>
          </template>
          <Button
            v-if="simActive || replayMode"
            variant="ghost"
            size="icon"
            class="h-7 w-7"
            @click="stepReplay(-1)"
          >
            <ChevronLeft class="h-4 w-4" />
          </Button>
          <Button
            v-if="simActive || replayMode"
            variant="ghost"
            size="icon"
            class="h-7 w-7"
            @click="stepReplay(1)"
          >
            <ChevronRight class="h-4 w-4" />
          </Button>
          <Badge v-if="simActive || replayMode" variant="outline">
            бар {{ Math.max(0, replayIdx + 1) }}/{{ candles.length }}
            <template v-if="replayCursorLabel"> · {{ replayCursorLabel }}</template>
            <template v-if="mid != null"> · {{ fmt(mid, 4) }}</template>
          </Badge>
          <Button
            size="icon"
            variant="outline"
            class="ml-auto h-7 w-7"
            :disabled="!selected"
            title="Обновить график"
            @click="loadChart"
          >
            <RefreshCw class="h-3.5 w-3.5" />
          </Button>
          </template>
          <Button
            v-else-if="chartPane === 'train'"
            size="icon"
            variant="outline"
            class="ml-auto h-7 w-7"
            title="Обновить кривую обучения"
            data-testid="train-chart-refresh"
            @click="loadLabQuality"
          >
            <RefreshCw class="h-3.5 w-3.5" />
          </Button>
          <div v-else class="ml-auto flex flex-wrap items-center gap-1">
            <button
              type="button"
              class="rounded border px-2 py-0.5 text-[11px] font-semibold"
              :class="llmMode === 'advisor' ? 'border-primary bg-primary/10 text-primary' : 'border-border text-muted-foreground'"
              data-testid="llm-mode-advisor"
              @click="llmMode = 'advisor'"
            >
              Советник
            </button>
            <button
              type="button"
              class="rounded border px-2 py-0.5 text-[11px] font-semibold"
              :class="llmMode === 'trade' ? 'border-primary bg-primary/10 text-primary' : 'border-border text-muted-foreground'"
              data-testid="llm-mode-trade"
              @click="llmMode = 'trade'"
            >
              Торговля
            </button>
            <Button
              size="icon"
              variant="outline"
              class="h-7 w-7"
              title="Обновить LLM-оценку"
              data-testid="llm-assess-refresh"
              :disabled="llmBusy"
              @click="refreshLlmAssess()"
            >
              <RefreshCw class="h-3.5 w-3.5" />
            </Button>
          </div>
        </div>

        <template v-if="chartPane === 'ohlc'">
          <div
            v-if="simBusy"
            class="mb-1.5 rounded-md border border-primary/30 bg-primary/10 px-2.5 py-2 text-xs text-primary"
            data-testid="sim-progress"
          >
            <p class="font-medium">{{ simProgress || 'Готовим симуляцию…' }}</p>
            <p class="mt-0.5 text-[10px] opacity-80">Не нажимайте повторно — один запрос уже идёт.</p>
            <div class="mt-1.5 h-1 overflow-hidden rounded-full bg-primary/20">
              <div class="h-full w-1/3 animate-pulse rounded-full bg-primary" />
            </div>
          </div>
          <p v-else class="mb-1.5 px-0.5 text-[10px] text-muted-foreground">
            Клик по графику — меню «Купить / Продать» по цене.
            <template v-if="simBookOn"> В симуляции капитал и позиции считаются локально по цене бара.</template>
          </p>
          <div
            v-if="simActive || replayMode"
            class="mb-1.5 flex flex-wrap items-center gap-1.5 px-0.5"
          >
            <Button size="sm" variant="outline" class="h-7 px-2 text-[11px]" @click="stepReplay(-50)">
              −50
            </Button>
            <Button size="sm" variant="outline" class="h-7 px-2 text-[11px]" @click="stepReplay(-10)">
              −10
            </Button>
            <Button size="sm" variant="outline" class="h-7 px-2 text-[11px]" title="На 1 бар назад" @click="stepReplay(-1)">
              −1
            </Button>
            <input
              class="h-7 min-w-[8rem] flex-1 accent-sky-600"
              type="range"
              :min="Math.max(4, simFloorBar)"
              :max="Math.max(4, candles.length - 1)"
              :value="Math.max(Math.max(4, simFloorBar), replayIdx)"
              :disabled="!candles.length"
              @input="onScrubInput"
              @change="onScrubChange"
            />
            <Button size="sm" variant="outline" class="h-7 px-2 text-[11px]" title="На 1 бар вперёд" @click="stepReplay(1)">
              +1
            </Button>
            <Button size="sm" variant="outline" class="h-7 px-2 text-[11px]" @click="stepReplay(10)">
              +10
            </Button>
            <Button size="sm" variant="outline" class="h-7 px-2 text-[11px]" @click="stepReplay(50)">
              +50
            </Button>
            <span v-if="simTrades.length" class="text-[10px] text-muted-foreground">
              сделок {{ simTrades.length }} · назад не раньше бара {{ simFloorBar + 1 }}
            </span>
          </div>
          <div class="mb-1.5 flex flex-wrap gap-1 lg:hidden">
            <button
              v-for="t in filteredWatch"
              :key="'m-' + t"
              type="button"
              class="rounded border border-border px-2 py-0.5 text-[11px] font-semibold"
              :class="selected === t ? 'border-primary bg-primary/10 text-primary' : 'text-muted-foreground'"
              @click="pickTicker(t)"
            >
              {{ t }}
            </button>
          </div>
        </template>

        <div ref="chartBox" class="relative min-h-0 flex-1 overflow-auto">
          <template v-if="chartPane === 'ohlc'">
            <OhlcChart
              v-if="displayCandles.length"
              :key="`${selected}-${chartInterval}`"
              :candles="displayCandles"
              :height="chartHeight"
              :lock-right-edge="simActive || replayMode"
              :score-markers="chartScoreMarkers"
              :trades="chartSimTrades"
              :ticker="selected"
              :cursor-score-pct="modelAdvice.pct"
              @bar-click="onChartBarClick"
            />
            <p v-else class="py-16 text-center text-xs text-muted-foreground">
              Нет свечей для {{ selected }}
            </p>
            <div
              v-if="chartMenu"
              data-chart-menu
              class="fixed z-50 min-w-[11rem] rounded-md border border-border bg-background p-1 shadow-lg"
              :style="{ left: `${chartMenu.x}px`, top: `${chartMenu.y}px` }"
              @click.stop
              @pointerdown.stop
            >
              <p class="px-2 py-1 text-[10px] text-muted-foreground">
                {{ fmt(chartMenu.price, 4) }} ₽
              </p>
              <button
                type="button"
                class="flex w-full rounded px-2 py-1.5 text-left text-xs font-semibold text-emerald-700 hover:bg-emerald-500/15 dark:text-emerald-300"
                @click="menuTrade('buy')"
              >
                Купить по {{ fmt(chartMenu.price, 4) }}
              </button>
              <button
                type="button"
                class="flex w-full rounded px-2 py-1.5 text-left text-xs font-semibold text-rose-700 hover:bg-rose-500/15 dark:text-rose-300"
                @click="menuTrade('sell')"
              >
                Продать по {{ fmt(chartMenu.price, 4) }}
              </button>
              <div class="my-1 border-t border-border" />
              <button
                v-if="simActive || replayMode"
                type="button"
                class="flex w-full rounded px-2 py-1.5 text-left text-xs hover:bg-muted/60"
                @click="menuSetCursor"
              >
                Курсор сюда
              </button>
              <button
                type="button"
                class="flex w-full rounded px-2 py-1.5 text-left text-[11px] text-muted-foreground hover:bg-muted/60"
                @click="closeChartMenu"
              >
                Закрыть
              </button>
            </div>
          </template>
          <TrainWfTimeChart
            v-else-if="chartPane === 'train'"
            class="px-0.5"
            :fold-rets="labQuality?.charts.fold_rets || []"
            :fold-tags="labQuality?.charts.fold_tags || []"
            :fold-times="labQuality?.charts.fold_times"
            :fold-sharpes="labQuality?.charts.fold_sharpes || []"
            :oos-sharpe="labQuality?.summary.oos_sharpe"
            :height="chartHeight"
          />
          <div v-else class="space-y-3 px-1 py-1" data-testid="llm-pane">
            <div class="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
              <span>
                Провайдер:
                <span class="text-foreground">{{
                  llmStatusOk === null ? '…' : llmStatusOk ? 'LLM online' : 'offline → эвристика'
                }}</span>
              </span>
              <span>· TF оценки ≥30м (сейчас {{ tfShortLabel(llmIntervalForAssess()) }})</span>
              <span v-if="llmAssess?.provider">
                · {{ llmAssess.provider }}
              </span>
            </div>
            <p v-if="!LLM_OK_INTERVALS.has(chartInterval) && chartPane === 'llm'" class="text-[11px] text-amber-700 dark:text-amber-300">
              Свечи могут быть 10м (альфа). LLM всё равно считает на ≥30м по цене курсора + новостям.
            </p>
            <div
              class="rounded-md border px-3 py-2"
              :class="
                llmAdviceTone === 'buy'
                  ? 'border-emerald-500/40 bg-emerald-500/10'
                  : llmAdviceTone === 'sell'
                    ? 'border-rose-500/40 bg-rose-500/10'
                    : 'border-border bg-muted/20'
              "
            >
              <div class="mb-1 flex items-center justify-between gap-2">
                <p class="text-[10px] uppercase tracking-wide text-muted-foreground">Сигнал LLM</p>
                <Badge
                  :variant="llmAdviceTone === 'buy' ? 'success' : llmAdviceTone === 'sell' ? 'destructive' : 'outline'"
                >
                  {{ llmAssess?.side || '—' }}
                  <template v-if="llmAssess?.confidence != null">
                    · {{ Math.round((llmAssess.confidence || 0) * 100) }}%
                  </template>
                </Badge>
              </div>
              <p class="text-sm leading-relaxed">{{ llmBusy ? 'Считаем…' : llmAssess?.summary || 'Нажмите обновить' }}</p>
              <ul v-if="llmAssess?.points?.length" class="mt-2 list-inside list-disc text-[11px] text-muted-foreground">
                <li v-for="(p, i) in llmAssess.points" :key="'p' + i">{{ p }}</li>
              </ul>
              <ul v-if="llmAssess?.risks?.length" class="mt-1 list-inside list-disc text-[11px] text-rose-700/90 dark:text-rose-300">
                <li v-for="(r, i) in llmAssess.risks" :key="'r' + i">{{ r }}</li>
              </ul>
              <p v-if="llmError" class="mt-2 text-[10px] text-destructive">{{ llmError }}</p>
              <div class="mt-2 flex flex-wrap gap-1">
                <Button size="sm" variant="secondary" :disabled="llmBusy" @click="refreshLlmAssess()">
                  <Sparkles class="h-3.5 w-3.5" />
                  {{ llmBusy ? '…' : 'Оценить LLM' }}
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  :disabled="llmMode !== 'trade' || !llmAssess?.side || llmAssess.side === 'HOLD'"
                  @click="applyLlmSide"
                >
                  В заявку
                </Button>
              </div>
            </div>
            <div>
              <p class="mb-1 text-[10px] uppercase tracking-wide text-muted-foreground">Новости (RSS)</p>
              <ul v-if="llmAssess?.news?.length" class="space-y-1.5">
                <li v-for="(n, i) in llmAssess.news" :key="'n' + i" class="text-[11px] leading-snug">
                  <a
                    v-if="n.url"
                    :href="n.url"
                    target="_blank"
                    rel="noopener noreferrer"
                    class="text-primary hover:underline"
                  >{{ n.title }}</a>
                  <span v-else>{{ n.title }}</span>
                  <span class="ml-1 text-muted-foreground">{{ n.published ? String(n.published).slice(0, 16) : '' }}</span>
                </li>
              </ul>
              <p v-else class="text-[11px] text-muted-foreground">Пока нет заголовков — нажмите «Оценить LLM»</p>
            </div>
          </div>
        </div>
      </Panel>

      <!-- Trade rail: book + ticket -->
      <div
        class="grid min-h-0 gap-2"
        :class="[
          mobileTab === 'trade' ? 'grid grid-rows-[minmax(180px,1fr)_auto]' : 'hidden',
          'lg:grid lg:grid-rows-[minmax(0,1fr)_auto]',
        ]"
      >
        <Panel
          :title="simActive || replayMode ? 'Стакан · TF' : 'Стакан'"
          class="min-h-0"
          body-class="!p-0 overflow-hidden flex flex-col"
        >
          <div
            v-if="simActive || replayMode"
            class="border-b border-border bg-sky-500/10 px-2 py-1 text-[10px] text-sky-800 dark:text-sky-200"
          >
            Проверка: уровни от бара курсора (без live-будущего)
          </div>
          <div
            class="grid grid-cols-[1fr_1fr] gap-px border-b border-border bg-border px-2 py-1 text-[10px] uppercase text-muted-foreground"
          >
            <span>Цена</span>
            <span class="text-right">Кол-во</span>
          </div>
          <div class="min-h-0 flex-1 overflow-auto font-mono text-[11px]">
            <button
              v-for="(a, i) in book.asks"
              :key="'a' + i"
              type="button"
              class="desk-book-ask grid w-full grid-cols-[1fr_1fr] px-2 py-0.5 text-left sell hover:brightness-95"
              @click="fillFromBook(Number(a.price), 'ask')"
            >
              <span>{{ fmt(a.price, 4) }}</span>
              <span class="text-right text-muted-foreground">{{ fmt(a.quantity ?? a.qty, 0) }}</span>
            </button>
            <div class="border-y border-border bg-muted/50 px-2 py-1 text-center text-[10px] text-primary">
              mid {{ mid != null ? fmt(mid, 4) : '—' }}
              <span class="text-muted-foreground"> · клик = лимит</span>
            </div>
            <button
              v-for="(b, i) in book.bids"
              :key="'b' + i"
              type="button"
              class="desk-book-bid grid w-full grid-cols-[1fr_1fr] px-2 py-0.5 text-left buy hover:brightness-95"
              @click="fillFromBook(Number(b.price), 'bid')"
            >
              <span>{{ fmt(b.price, 4) }}</span>
              <span class="text-right text-muted-foreground">{{ fmt(b.quantity ?? b.qty, 0) }}</span>
            </button>
            <p
              v-if="!book.asks.length && !book.bids.length"
              class="px-2 py-8 text-center text-xs text-muted-foreground"
            >
              {{
                simActive || replayMode
                  ? 'Нет свечи курсора для стакана'
                  : 'Нет стакана — «Подключить» и «Подписка»'
              }}
            </p>
          </div>
        </Panel>

        <Panel title="Заявка" class="shrink-0" body-class="!p-2.5 space-y-2">
          <div
            v-if="isModelAlgo"
            class="rounded-md border px-2 py-2"
            data-testid="model-advice"
            :class="
              modelAdvice.tone === 'buy'
                ? 'border-emerald-500/40 bg-emerald-500/10'
                : modelAdvice.tone === 'sell'
                  ? 'border-rose-500/40 bg-rose-500/10'
                  : 'border-border bg-muted/30'
            "
          >
            <div class="mb-1 flex items-center justify-between gap-2">
              <p class="text-[10px] uppercase tracking-wide text-muted-foreground">Оценка модели</p>
              <Badge
                :variant="modelAdvice.tone === 'buy' ? 'success' : modelAdvice.tone === 'sell' ? 'destructive' : 'outline'"
                class="normal-case tracking-normal"
              >
                {{ modelAdvice.side }}
                <template v-if="modelAdvice.pct != null"> · {{ modelAdvice.pct }}%</template>
              </Badge>
            </div>
            <p class="text-xs font-medium">{{ modelAdvice.label }}</p>
            <p class="mt-0.5 text-[11px] text-muted-foreground">{{ modelAdvice.detail }}</p>
            <p v-if="scoreNote" class="mt-1 text-[10px] text-primary">{{ scoreNote }}</p>
            <p v-if="scoreError" class="mt-1 text-[10px] text-destructive">{{ scoreError }}</p>
            <div class="mt-2 flex flex-wrap gap-1">
              <Button
                size="sm"
                variant="secondary"
                :disabled="scoreBusy || simBusy"
                @click="refreshModelScore({ force: true })"
              >
                <Sparkles class="h-3.5 w-3.5" />
                {{ scoreBusy ? 'Считаем…' : 'Обновить оценку' }}
              </Button>
              <Button
                size="sm"
                variant="outline"
                v-if="!catalogRankScore"
                :disabled="modelAdvice.side === '—' || modelAdvice.side === 'HOLD'"
                @click="applyModelSide"
              >
                Подставить в заявку
              </Button>
            </div>
          </div>
          <div
            v-if="isLlmAlgo && (props.algo === 'llm' || llmAssess || llmBusy || chartPane === 'llm')"
            class="rounded-md border px-2 py-2"
            data-testid="llm-advice"
            :class="
              llmAdviceTone === 'buy'
                ? 'border-emerald-500/40 bg-emerald-500/10'
                : llmAdviceTone === 'sell'
                  ? 'border-rose-500/40 bg-rose-500/10'
                  : 'border-border bg-muted/30'
            "
          >
            <div class="mb-1 flex items-center justify-between gap-2">
              <p class="text-[10px] uppercase tracking-wide text-muted-foreground">
                LLM · {{ llmMode === 'trade' ? 'торговля' : 'советник' }}
              </p>
              <Badge
                :variant="llmAdviceTone === 'buy' ? 'success' : llmAdviceTone === 'sell' ? 'destructive' : 'outline'"
                class="normal-case tracking-normal"
              >
                {{ llmBusy ? '…' : llmAssess?.side || '—' }}
              </Badge>
            </div>
            <p class="text-[11px] text-muted-foreground">
              {{ llmBusy ? 'Считаем новости и сигнал…' : llmAssess?.summary || 'Оцените новости и сигнал' }}
            </p>
            <div class="mt-2 flex flex-wrap gap-1">
              <Button size="sm" variant="secondary" :disabled="llmBusy" @click="refreshLlmAssess()">
                LLM
              </Button>
              <Button
                size="sm"
                variant="outline"
                :disabled="llmMode !== 'trade' || !llmAssess?.side || llmAssess.side === 'HOLD'"
                @click="applyLlmSide"
              >
                LLM → заявка
              </Button>
            </div>
          </div>
          <div class="grid grid-cols-2 gap-1">
            <Button
              :variant="side === 'buy' ? 'buy' : 'outline'"
              size="sm"
              @click="side = 'buy'"
            >
              Покупка
            </Button>
            <Button
              :variant="side === 'sell' ? 'sell' : 'outline'"
              size="sm"
              @click="
                side = 'sell';
                if (simBookOn) {
                  const a = simSellableLots(selected);
                  if (a > 0) qty = a;
                }
              "
            >
              Продажа
            </Button>
          </div>
          <div class="grid grid-cols-2 gap-2">
            <label class="block text-[10px] uppercase text-muted-foreground">
              Тип
              <select
                v-model="orderType"
                class="mt-1 flex h-8 w-full rounded-md border border-input bg-muted/30 px-2 text-sm"
              >
                <option value="market">рыночная</option>
                <option value="limit">лимитная</option>
              </select>
            </label>
            <label class="block text-[10px] uppercase text-muted-foreground">
              Лоты
              <Input v-model.number="qty" type="number" min="1" class="mt-1" />
            </label>
            <label
              v-if="orderType === 'limit'"
              class="col-span-2 block text-[10px] uppercase text-muted-foreground"
            >
              Цена
              <Input v-model.number="limitPrice" type="number" class="mt-1" />
            </label>
            <p class="col-span-2 text-[11px] text-muted-foreground">
              {{ selected }} · {{ orderLots }} лот = {{ orderShares }} шт
              <template v-if="orderNotional != null"> · ≈ {{ fmtMoney(orderNotional) }}</template>
              <template v-if="side === 'buy' && orderMargin != null && leverage > 1">
                · маржа {{ fmtMoney(orderMargin) }} (×{{ leverage }})
              </template>
              <template v-if="simBookOn && side === 'sell'">
                · можно продать {{ simSellableLots(selected) }} лот
              </template>
            </p>
          </div>
          <div class="flex flex-wrap items-center gap-1">
            <span class="text-[10px] uppercase text-muted-foreground">Плечо</span>
            <button
              v-for="n in [1, 2, 3, 5, 10]"
              :key="'lev' + n"
              type="button"
              class="rounded border px-2 py-0.5 text-[11px] font-semibold"
              :class="
                leverage === n
                  ? 'border-primary bg-primary/10 text-primary'
                  : 'border-border text-muted-foreground'
              "
              @click="leverage = n"
            >
              ×{{ n }}
            </button>
          </div>
          <details class="rounded-md border border-border px-2 py-1.5">
            <summary class="cursor-pointer text-[11px] text-muted-foreground">Стоп / тейк</summary>
            <div class="mt-2 grid grid-cols-2 gap-2">
              <label class="block text-[10px] uppercase text-muted-foreground">
                Стоп ₽
                <Input v-model.number="stopLoss" type="number" class="mt-1" placeholder="опц." />
              </label>
              <label class="block text-[10px] uppercase text-muted-foreground">
                Тейк ₽
                <Input v-model.number="takeProfit" type="number" class="mt-1" placeholder="опц." />
              </label>
            </div>
          </details>
          <Button
            class="w-full"
            size="lg"
            :variant="side === 'buy' ? 'buy' : 'sell'"
            :disabled="
              busy ||
              (!(simActive || replayMode) && (!connected || (side === 'buy' && !canBuySelected))) ||
              ((simActive || replayMode) && !cursorCandle())
            "
            @click="place"
          >
            {{
              simActive || replayMode
                ? `${side === 'buy' ? 'Купить' : 'Продать'} по цене бара`
                : `${side === 'buy' ? 'Купить' : 'Продать'} ${selected}`
            }}
          </Button>
        </Panel>
      </div>
    </div>

    <!-- Account / bottom dock -->
    <Panel
      class="shrink-0"
      :class="mobileTab === 'account' ? 'min-h-0 flex-1 lg:flex-none' : ''"
      body-class="!p-0 flex min-h-0 flex-col"
    >
      <div class="flex shrink-0 flex-wrap items-center gap-1 border-b border-border px-2 py-1.5">
        <button
          v-for="t in bottomTabs"
          :key="t.id"
          type="button"
          class="desk-tab"
          :class="bottomTab === t.id ? 'desk-tab-active' : ''"
          @click="bottomTab = t.id"
        >
          {{ t.label }}
        </button>
      </div>

      <div
        class="min-h-0 overflow-auto"
        :class="mobileTab === 'account' ? 'flex-1' : 'max-h-[220px] lg:max-h-[240px]'"
      >
        <DataTable
          v-if="bottomTab === 'positions'"
          :columns="posCols"
          :rows="posRows"
          dense
          empty="Нет позиций"
        >
          <template #cell-price="{ value }">{{ fmt(value, 4) }}</template>
          <template #cell-avg="{ value }">{{ fmt(value, 4) }}</template>
          <template #cell-value="{ value }">{{ fmtMoney(value) }}</template>
          <template #cell-debt="{ value }">{{ Number(value) > 0 ? fmtMoney(value) : '—' }}</template>
          <template #cell-pnl="{ value }">
            <span :class="Number(value) >= 0 ? 'buy' : 'sell'">{{ fmtMoney(value) }}</span>
          </template>
          <template #cell-act="{ row }">
            <button
              type="button"
              class="text-[10px] uppercase text-destructive hover:underline"
              @click.stop="closePos(String(row.ticker))"
            >
              Закрыть
            </button>
          </template>
        </DataTable>

        <DataTable
          v-else-if="bottomTab === 'orders'"
          :columns="orderCols"
          :rows="orderRows"
          dense
          empty="Нет заявок"
        >
          <template #cell-side="{ value }">
            <span :class="String(value).includes('покуп') ? 'buy' : 'sell'">{{ value }}</span>
          </template>
          <template #cell-price="{ value }">{{ fmt(value, 4) }}</template>
        </DataTable>

        <div v-else-if="bottomTab === 'cash'" class="grid gap-2 p-2 lg:grid-cols-2">
          <DataTable
            :columns="cashCols"
            :rows="cashRows"
            dense
            empty="Нет денежных остатков"
          >
            <template #cell-free="{ value }">{{ fmt(value) }}</template>
            <template #cell-locked="{ value }">{{ fmt(value) }}</template>
            <template #cell-total="{ value }">{{ fmt(value) }}</template>
            <template #cell-value="{ value }">{{ fmtMoney(value) }}</template>
          </DataTable>
          <DataTable
            v-if="depoRows.length"
            :columns="depoCols"
            :rows="depoRows"
            dense
            empty="—"
          />
        </div>

      </div>
    </Panel>

    <ConfirmBar
      :open="confirmReal"
      title="Включить реальный БКС?"
      detail="Заявки уйдут на биржу через Trade API. Проверьте токен write и лимиты."
      confirm-label="Включить реальный"
      danger
      @cancel="confirmReal = false"
      @confirm="doConnect"
    />
  </div>
</template>
