<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, shallowRef, watch } from "vue"
import {
  createChart,
  LineStyle,
  TickMarkType,
  type IChartApi,
  type ISeriesApi,
  type CandlestickData,
  type HistogramData,
  type LineData,
  type LineWidth,
  type SeriesMarker,
  type Time,
} from "lightweight-charts"
import {
  INDICATOR_OPTIONS,
  chartCandleColors,
  computeBollinger,
  computeEma,
  computeSma,
  defaultIndicators,
  type IndicatorId,
  type OhlcPoint,
} from "@/lib/chartIndicators"
import { cn } from "@/lib/utils"
import { useThemeStore } from "@/stores/theme"

export type ChartTrade = {
  time: number
  side: "buy" | "sell"
  ticker?: string
  weight?: number
  delta?: number
  price?: number
}

export type ChartScoreMarker = {
  time: number
  score: number
  text?: string
  side?: "buy" | "sell" | "hold"
}

const props = withDefaults(
  defineProps<{
    /** ohlc — свечи + объём/индикаторы; line — кривая (equity и т.п.) */
    mode?: "ohlc" | "line"
    candles?: OhlcPoint[]
    /** Для mode=line: значения по оси Y */
    values?: number[]
    /** Опциональные timestamps для line; иначе 1..n */
    times?: number[]
    trades?: ChartTrade[]
    /** Оценка модели по барам — % на графике */
    scoreMarkers?: ChartScoreMarker[]
    /** Текущий % оценки у правого края (оверлей) */
    cursorScorePct?: number | null
    /** Фильтр маркеров сделок по тикеру */
    ticker?: string
    height?: number
    /** Показывать тумблеры индикаторов (только ohlc) */
    indicators?: boolean
    lineColor?: string
    class?: string
    /** Симуляция/TF: правый край у курсора, зум не сбрасывать */
    lockRightEdge?: boolean
  }>(),
  {
    mode: "ohlc",
    candles: () => [],
    values: () => [],
    times: () => [],
    trades: () => [],
    scoreMarkers: () => [],
    cursorScorePct: null,
    height: 360,
    indicators: true,
    lineColor: "#3b82f6",
    lockRightEdge: false,
  },
)

export type ChartBarClick = {
  time: number
  price: number
  logicalIndex: number
  barIndex: number
  clientX: number
  clientY: number
}

const emit = defineEmits<{
  "bar-click": [ChartBarClick]
}>()

const theme = useThemeStore()
const enabled = reactive(defaultIndicators())
const el = shallowRef<HTMLDivElement | null>(null)

let chart: IChartApi | null = null
let candleSeries: ISeriesApi<"Candlestick"> | null = null
let volumeSeries: ISeriesApi<"Histogram"> | null = null
let mainLine: ISeriesApi<"Line"> | null = null
const overlayLines: Partial<Record<string, ISeriesApi<"Line">>> = {}
let lastBarN = 0
let clickBound = false

const showToggles = computed(() => props.mode === "ohlc" && props.indicators)

function destroy() {
  chart?.remove()
  chart = null
  candleSeries = null
  volumeSeries = null
  mainLine = null
  clickBound = false
  lastBarN = 0
  for (const k of Object.keys(overlayLines)) delete overlayLines[k]
}

function toggle(id: IndicatorId) {
  enabled[id] = !enabled[id]
  render()
}

function formatTickMark(time: Time, tickMarkType: TickMarkType): string {
  // BusinessDay object from LWC
  if (time && typeof time === "object" && "year" in time) {
    const bd = time as { year: number; month: number; day: number }
    const d = new Date(Date.UTC(bd.year, bd.month - 1, bd.day))
    if (tickMarkType === TickMarkType.Year) return String(bd.year)
    if (tickMarkType === TickMarkType.Month) {
      return d.toLocaleDateString("ru-RU", { month: "short", year: "2-digit", timeZone: "UTC" })
    }
    return d.toLocaleDateString("ru-RU", { day: "2-digit", month: "2-digit", timeZone: "UTC" })
  }
  const sec = typeof time === "number" ? time : Number(time)
  if (!Number.isFinite(sec)) return ""
  const d = new Date(sec * 1000)
  if (Number.isNaN(d.getTime())) return ""
  if (tickMarkType === TickMarkType.Year) {
    return d.toLocaleDateString("ru-RU", { year: "numeric" })
  }
  if (tickMarkType === TickMarkType.Month) {
    return d.toLocaleDateString("ru-RU", { month: "short", year: "2-digit" })
  }
  if (tickMarkType === TickMarkType.DayOfMonth) {
    return d.toLocaleDateString("ru-RU", { day: "2-digit", month: "2-digit" })
  }
  // Time / TimeWithSeconds — часы:минуты (+ дата при смене суток)
  return d.toLocaleString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  })
}

function ensureChart(height: number, layout: ReturnType<typeof chartCandleColors>["layout"], grid: ReturnType<typeof chartCandleColors>["grid"]) {
  if (!el.value) return null
  // Fixed height only — autoSize + flex parents causes infinite vertical growth.
  if (!chart) {
    chart = createChart(el.value, {
      width: Math.max(el.value.clientWidth || 320, 1),
      height,
      layout,
      grid,
      rightPriceScale: { borderVisible: false },
      timeScale: {
        borderVisible: false,
        timeVisible: true,
        secondsVisible: false,
        tickMarkFormatter: formatTickMark,
      },
      localization: {
        locale: "ru-RU",
        dateFormat: "dd.MM.yyyy",
        timeFormatter: (t: Time) => formatTickMark(t, TickMarkType.Time),
      },
      autoSize: false,
      crosshair: { mode: 1 },
    })
    bindChartClick()
  } else {
    chart.applyOptions({
      width: Math.max(el.value.clientWidth || 320, 1),
      height,
      layout,
      grid,
      timeScale: {
        timeVisible: true,
        secondsVisible: false,
        tickMarkFormatter: formatTickMark,
      },
      localization: {
        locale: "ru-RU",
        dateFormat: "dd.MM.yyyy",
        timeFormatter: (t: Time) => formatTickMark(t, TickMarkType.Time),
      },
    })
  }
  return chart
}

function clearOverlays(keep: Set<string>) {
  if (!chart) return
  for (const key of Object.keys(overlayLines)) {
    if (!keep.has(key) && overlayLines[key]) {
      chart.removeSeries(overlayLines[key]!)
      delete overlayLines[key]
    }
  }
}

function upsertLine(
  key: string,
  data: LineData[],
  color: string,
  opts?: {
    lineWidth?: LineWidth
    lineStyle?: LineStyle
    title?: string
    lastValueVisible?: boolean
  },
) {
  if (!chart) return
  const lineWidth = opts?.lineWidth ?? 2
  const lineStyle = opts?.lineStyle ?? LineStyle.Solid
  const title = opts?.title ?? ""
  const lastValueVisible = opts?.lastValueVisible ?? false
  let s = overlayLines[key]
  if (!s) {
    s = chart.addLineSeries({
      color,
      lineWidth,
      lineStyle,
      title,
      priceLineVisible: false,
      lastValueVisible,
      crosshairMarkerVisible: false,
    })
    overlayLines[key] = s
  } else {
    s.applyOptions({ color, lineWidth, lineStyle, title, lastValueVisible })
  }
  s.setData(data)
}

function finite(n: unknown): n is number {
  return typeof n === "number" && Number.isFinite(n)
}

/** LWC требует уникальные возрастающие time и finite OHLC. */
function sanitizeCandles(bars: OhlcPoint[]): OhlcPoint[] {
  const out: OhlcPoint[] = []
  let lastT = -Infinity
  for (const raw of bars) {
    if (!finite(raw.time) || !finite(raw.open) || !finite(raw.high) || !finite(raw.low) || !finite(raw.close)) {
      continue
    }
    let t = Math.trunc(raw.time)
    // если бэкенд отдал us/ms по ошибке — подтянуть к unix-секундам
    if (t > 1e14) t = Math.trunc(t / 1e9)
    else if (t > 1e11) t = Math.trunc(t / 1e3)
    if (t <= lastT) t = lastT + 1
    lastT = t
    const open = Number(raw.open)
    const close = Number(raw.close)
    let high = Number(raw.high)
    let low = Number(raw.low)
    high = Math.max(high, open, close)
    low = Math.min(low, open, close)
    out.push({
      time: t,
      open,
      high,
      low,
      close,
      volume: finite(raw.volume) ? Number(raw.volume) : 0,
    })
  }
  return out
}

function renderOhlc(c: ReturnType<typeof chartCandleColors>) {
  if (!chart) return
  const bars = sanitizeCandles(props.candles || [])
  const volOn = enabled.volume
  const timeSet = new Set(bars.map((b) => b.time))

  // drop line series if switching modes
  if (mainLine) {
    chart.removeSeries(mainLine)
    mainLine = null
  }

  if (!candleSeries) {
    candleSeries = chart.addCandlestickSeries({
      upColor: c.up,
      downColor: c.down,
      borderUpColor: c.up,
      borderDownColor: c.down,
      wickUpColor: c.up,
      wickDownColor: c.down,
    })
  } else {
    candleSeries.applyOptions({
      upColor: c.up,
      downColor: c.down,
      borderUpColor: c.up,
      borderDownColor: c.down,
      wickUpColor: c.up,
      wickDownColor: c.down,
    })
  }
  candleSeries.priceScale().applyOptions({
    scaleMargins: { top: 0.05, bottom: volOn ? 0.28 : 0.05 },
  })

  candleSeries.setData(
    bars.map((x) => ({
      time: x.time as Time,
      open: x.open,
      high: x.high,
      low: x.low,
      close: x.close,
    })) as CandlestickData[],
  )

  if (volOn) {
    if (!volumeSeries) {
      volumeSeries = chart.addHistogramSeries({
        priceScaleId: "volume",
        priceFormat: { type: "volume" },
      })
      chart.priceScale("volume").applyOptions({
        scaleMargins: { top: 0.78, bottom: 0 },
      })
    }
    volumeSeries.setData(
      bars.map((x) => ({
        time: x.time as Time,
        value: Number(x.volume) || 0,
        color: x.close >= x.open ? c.volUp : c.volDown,
      })) as HistogramData[],
    )
  } else if (volumeSeries) {
    chart.removeSeries(volumeSeries)
    volumeSeries = null
  }

  const want: Array<{ key: string; data: LineData[]; color: string }> = []
  if (enabled.sma20) {
    want.push({
      key: "sma20",
      color: c.sma20,
      data: computeSma(bars, 20).map((p) => ({ time: p.time as Time, value: p.value })),
    })
  }
  if (enabled.sma50) {
    want.push({
      key: "sma50",
      color: c.sma50,
      data: computeSma(bars, 50).map((p) => ({ time: p.time as Time, value: p.value })),
    })
  }
  if (enabled.ema12) {
    want.push({
      key: "ema12",
      color: c.ema12,
      data: computeEma(bars, 12).map((p) => ({ time: p.time as Time, value: p.value })),
    })
  }
  if (enabled.bb20) {
    const bb = computeBollinger(bars, 20, 2)
    want.push(
      { key: "bb_mid", color: c.bb, data: bb.mid.map((p) => ({ time: p.time as Time, value: p.value })) },
      { key: "bb_up", color: c.bb, data: bb.upper.map((p) => ({ time: p.time as Time, value: p.value })) },
      { key: "bb_lo", color: c.bb, data: bb.lower.map((p) => ({ time: p.time as Time, value: p.value })) },
    )
  }
  const wantLines = want
  clearOverlays(new Set(wantLines.map((w) => w.key)))
  for (const line of wantLines) {
    upsertLine(line.key, line.data, line.color)
  }

  // маркеры только на существующие бары; один маркер на time
  const byTime = new Map<number, SeriesMarker<Time>>()
  for (const t of props.trades || []) {
    if (props.ticker && t.ticker && t.ticker !== props.ticker) continue
    if (!finite(t.time)) continue
    let ts = Math.trunc(t.time)
    if (ts > 1e14) ts = Math.trunc(ts / 1e9)
    else if (ts > 1e11) ts = Math.trunc(ts / 1e3)
    if (!timeSet.has(ts)) continue
    const pct = t.delta != null ? `${(Math.abs(t.delta) * 100).toFixed(1)}%` : ""
    const w = t.weight != null ? `${(t.weight * 100).toFixed(0)}%` : ""
    const label =
      t.side === "buy"
        ? `вход${pct ? ` ${pct}` : ""}${w ? ` → ${w}` : ""}`
        : `выход${pct ? ` ${pct}` : ""}${w ? ` → ${w}` : ""}`
    byTime.set(ts, {
      time: ts as Time,
      position: t.side === "buy" ? "belowBar" : "aboveBar",
      color: t.side === "buy" ? c.up : c.down,
      shape: t.side === "buy" ? "arrowUp" : "arrowDown",
      text: label,
    })
  }
  const barTimes = bars.map((b) => b.time)
  for (const s of props.scoreMarkers || []) {
    if (!finite(s.time) || !finite(s.score)) continue
    let ts = Math.trunc(s.time)
    if (ts > 1e14) ts = Math.trunc(ts / 1e9)
    else if (ts > 1e11) ts = Math.trunc(ts / 1e3)
    // snap to nearest existing bar ≤ score time (TF mismatch)
    if (!timeSet.has(ts)) {
      let lo = 0
      let hi = barTimes.length - 1
      let best = -1
      while (lo <= hi) {
        const mid = (lo + hi) >> 1
        if (barTimes[mid]! <= ts) {
          best = mid
          lo = mid + 1
        } else {
          hi = mid - 1
        }
      }
      if (best < 0) continue
      // маркер из «будущего» (после последнего бара) нельзя лепить на последнюю свечу — это ложный сигнал
      if (best === barTimes.length - 1 && barTimes.length > 1) {
        const step = barTimes[best]! - barTimes[best - 1]!
        if (ts - barTimes[best]! > Math.max(step, 1)) continue
      }
      ts = barTimes[best]!
    }
    const side = s.side || (s.score >= 0.58 ? "buy" : s.score <= 0.42 ? "sell" : "hold")
    const pct = `${(s.score * 100).toFixed(1)}%`
    const label = s.text || (side === "hold" ? pct : `${side.toUpperCase()} ${pct}`)
    // score markers yield to trade markers on same bar
    if (byTime.has(ts)) continue
    byTime.set(ts, {
      time: ts as Time,
      position: side === "buy" ? "belowBar" : "aboveBar",
      color: side === "buy" ? c.up : side === "sell" ? c.down : "#94a3b8",
      shape: side === "buy" ? "arrowUp" : side === "sell" ? "arrowDown" : "circle",
      text: label,
    })
  }
  candleSeries.setMarkers([...byTime.values()].sort((a, b) => Number(a.time) - Number(b.time)))
}

function renderLine(c: ReturnType<typeof chartCandleColors>) {
  if (!chart) return

  if (candleSeries) {
    chart.removeSeries(candleSeries)
    candleSeries = null
  }
  if (volumeSeries) {
    chart.removeSeries(volumeSeries)
    volumeSeries = null
  }
  clearOverlays(new Set())

  if (!mainLine) {
    mainLine = chart.addLineSeries({
      color: props.lineColor || "#3b82f6",
      lineWidth: 2,
      priceLineVisible: false,
    })
  } else {
    mainLine.applyOptions({ color: props.lineColor || "#3b82f6" })
  }
  mainLine.priceScale().applyOptions({
    scaleMargins: { top: 0.08, bottom: 0.08 },
  })

  const vals = props.values || []
  const times = props.times || []
  const data: LineData[] = []
  let lastT = -Infinity
  for (let i = 0; i < vals.length; i++) {
    const v = vals[i]
    if (!finite(v)) continue
    let t = finite(times[i]) ? Math.trunc(times[i]) : i + 1
    if (t > 1e14) t = Math.trunc(t / 1e9)
    else if (t > 1e11) t = Math.trunc(t / 1e3)
    if (t <= lastT) t = lastT + 1
    lastT = t
    data.push({ time: t as Time, value: v })
  }
  mainLine.setData(data)
  // silence unused in line mode
  void c
}

function bindChartClick() {
  if (!chart || clickBound) return
  clickBound = true
  chart.subscribeClick((param) => {
    if (!param.point || param.time == null || !candleSeries || !el.value) return
    const price = candleSeries.coordinateToPrice(param.point.y)
    if (price == null || !Number.isFinite(price)) return
    let t = param.time as number | { year: number; month: number; day: number }
    let timeSec: number
    if (typeof t === "object" && t && "year" in t) {
      timeSec = Math.floor(Date.UTC(t.year, t.month - 1, t.day) / 1000)
    } else {
      timeSec = Number(t)
    }
    if (!Number.isFinite(timeSec)) return
    const bars = props.candles || []
    let barIndex = bars.findIndex((b) => Math.trunc(Number(b.time)) === Math.trunc(timeSec))
    if (barIndex < 0) {
      let best = 0
      let bestD = Infinity
      for (let i = 0; i < bars.length; i++) {
        const d = Math.abs(Math.trunc(Number(bars[i].time)) - Math.trunc(timeSec))
        if (d < bestD) {
          bestD = d
          best = i
        }
      }
      barIndex = bars.length ? best : -1
    }
    const logicalIndex =
      param.logical != null && Number.isFinite(Number(param.logical))
        ? Math.round(Number(param.logical))
        : barIndex
    const rect = el.value.getBoundingClientRect()
    emit("bar-click", {
      time: timeSec,
      price: Number(price),
      logicalIndex,
      barIndex,
      clientX: rect.left + param.point.x,
      clientY: rect.top + param.point.y,
    })
  })
}

function applyViewport(barN: number) {
  if (!chart || props.mode !== "ohlc") return
  const ts = chart.timeScale()
  try {
    const prev = ts.getVisibleLogicalRange()
    const had = lastBarN > 0
    const delta = barN - lastBarN

    if (props.lockRightEdge && had && prev) {
      if (delta === 0) {
        // тот же курсор — позицию не трогаем
        ts.setVisibleLogicalRange(prev)
      } else if (Math.abs(delta) <= 60) {
        // шаг ±N баров: сдвигаем окно на delta, зум и якорь без скачка
        ts.setVisibleLogicalRange({ from: prev.from + delta, to: prev.to + delta })
      } else {
        // большой прыжок слайдером — сохранить ширину, правый край у курсора
        const width = Math.max(24, prev.to - prev.from)
        const to = barN + 2
        ts.setVisibleLogicalRange({ from: to - width, to })
      }
    } else if (had && prev) {
      ts.setVisibleLogicalRange(prev)
    } else {
      ts.fitContent()
    }
  } catch {
    try {
      ts.fitContent()
    } catch {
      /* ignore */
    }
  }
  lastBarN = barN
}

function render() {
  if (!el.value) return
  const dark = theme.mode === "dark"
  const c = chartCandleColors(dark)
  ensureChart(props.height, c.layout, c.grid)
  if (!chart) return

  if (props.mode === "line") renderLine(c)
  else renderOhlc(c)

  const barN = (props.candles || []).length
  applyViewport(barN)
}

let ro: ResizeObserver | null = null

onMounted(() => {
  render()
  // Observe width of parent only — never height (avoids grow loops with canvas).
  if (typeof ResizeObserver !== "undefined" && el.value?.parentElement) {
    let lastW = 0
    ro = new ResizeObserver((entries) => {
      if (!chart) return
      const w = Math.max(Math.floor(entries[0]?.contentRect.width || 0), 1)
      if (Math.abs(w - lastW) < 2) return
      lastW = w
      chart.applyOptions({ width: w, height: props.height })
    })
    ro.observe(el.value.parentElement)
  }
})
watch(
  () => [
    props.mode,
    props.candles,
    props.candles?.length,
    props.candles?.length ? props.candles[props.candles.length - 1]?.time : null,
    props.candles?.length ? props.candles[props.candles.length - 1]?.close : null,
    props.values,
    props.times,
    props.trades,
    props.scoreMarkers,
    props.ticker,
    props.height,
    props.lineColor,
    props.lockRightEdge,
  ],
  render,
  { deep: false },
)
watch(() => theme.mode, render)
onBeforeUnmount(() => {
  ro?.disconnect()
  ro = null
  destroy()
})
</script>

<template>
  <div :class="cn('relative flex w-full flex-col gap-2', props.class)">
    <div v-if="showToggles" class="flex flex-wrap gap-2">
      <button
        v-for="opt in INDICATOR_OPTIONS"
        :key="opt.id"
        type="button"
        class="rounded-lg border px-2 py-1 text-[11px] transition-colors"
        :class="
          enabled[opt.id]
            ? 'border-primary/50 bg-primary/20 text-foreground'
            : 'border-white/10 text-muted-foreground hover:bg-white/10'
        "
        @click="toggle(opt.id)"
      >
        {{ opt.label }}
      </button>
    </div>
    <div class="relative w-full">
      <div
        ref="el"
        class="w-full shrink-0 rounded-xl border border-border"
        :style="{ height: `${height}px` }"
      />
      <div
        v-if="cursorScorePct != null && Number.isFinite(cursorScorePct)"
        class="pointer-events-none absolute right-2 top-2 z-10 rounded-md border border-border/80 bg-background/90 px-2 py-1 text-[11px] font-semibold tabular-nums shadow-sm backdrop-blur-sm"
        :class="
          cursorScorePct >= 58
            ? 'text-emerald-500'
            : cursorScorePct <= 42
              ? 'text-rose-500'
              : 'text-muted-foreground'
        "
      >
        модель {{ Number(cursorScorePct).toFixed(1) }}%
      </div>
    </div>
  </div>
</template>
