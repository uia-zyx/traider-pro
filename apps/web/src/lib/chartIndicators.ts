export type OhlcPoint = {
  time: number
  open: number
  high: number
  low: number
  close: number
  volume?: number
}

export type IndicatorId = "volume" | "sma20" | "sma50" | "ema12" | "bb20"

export const INDICATOR_OPTIONS: Array<{ id: IndicatorId; label: string; defaultOn: boolean }> = [
  { id: "volume", label: "Объём", defaultOn: true },
  { id: "sma20", label: "SMA 20", defaultOn: false },
  { id: "sma50", label: "SMA 50", defaultOn: false },
  { id: "ema12", label: "EMA 12", defaultOn: false },
  { id: "bb20", label: "Bollinger 20", defaultOn: false },
]

export function defaultIndicators(): Record<IndicatorId, boolean> {
  return Object.fromEntries(INDICATOR_OPTIONS.map((o) => [o.id, o.defaultOn])) as Record<
    IndicatorId,
    boolean
  >
}

export function chartCandleColors(dark: boolean) {
  return {
    layout: {
      background: { color: "transparent" as const },
      textColor: dark ? "#cbd5e1" : "#334155",
    },
    grid: {
      vertLines: { color: dark ? "rgba(148,163,184,0.12)" : "rgba(100,116,139,0.18)" },
      horzLines: { color: dark ? "rgba(148,163,184,0.12)" : "rgba(100,116,139,0.18)" },
    },
    up: dark ? "#22c55e" : "#15803d",
    down: dark ? "#ef4444" : "#dc2626",
    volUp: dark ? "rgba(34,197,94,0.45)" : "rgba(21,128,61,0.35)",
    volDown: dark ? "rgba(239,68,68,0.45)" : "rgba(220,38,38,0.35)",
    sma20: dark ? "#38bdf8" : "#0284c7",
    sma50: dark ? "#a78bfa" : "#7c3aed",
    ema12: dark ? "#fbbf24" : "#d97706",
    bb: dark ? "rgba(148,163,184,0.7)" : "rgba(100,116,139,0.65)",
  }
}

function rollingMean(values: number[], period: number): Array<number | null> {
  const out: Array<number | null> = Array(values.length).fill(null)
  if (period <= 0 || values.length < period) return out
  let sum = 0
  for (let i = 0; i < values.length; i++) {
    sum += values[i]
    if (i >= period) sum -= values[i - period]
    if (i >= period - 1) out[i] = sum / period
  }
  return out
}

function rollingStd(values: number[], period: number, means: Array<number | null>): Array<number | null> {
  const out: Array<number | null> = Array(values.length).fill(null)
  for (let i = period - 1; i < values.length; i++) {
    const m = means[i]
    if (m == null) continue
    let acc = 0
    for (let j = i - period + 1; j <= i; j++) {
      const d = values[j] - m
      acc += d * d
    }
    out[i] = Math.sqrt(acc / period)
  }
  return out
}

export function computeSma(bars: OhlcPoint[], period: number) {
  const closes = bars.map((b) => b.close)
  const means = rollingMean(closes, period)
  return bars
    .map((b, i) => (means[i] == null ? null : { time: b.time, value: means[i]! }))
    .filter(Boolean) as Array<{ time: number; value: number }>
}

export function computeEma(bars: OhlcPoint[], period: number) {
  const out: Array<{ time: number; value: number }> = []
  if (!bars.length || period <= 0) return out
  const k = 2 / (period + 1)
  let ema = bars[0].close
  for (let i = 0; i < bars.length; i++) {
    ema = i === 0 ? bars[i].close : bars[i].close * k + ema * (1 - k)
    if (i >= period - 1) out.push({ time: bars[i].time, value: ema })
  }
  return out
}

export function computeBollinger(bars: OhlcPoint[], period = 20, mult = 2) {
  const closes = bars.map((b) => b.close)
  const means = rollingMean(closes, period)
  const stds = rollingStd(closes, period, means)
  const mid: Array<{ time: number; value: number }> = []
  const upper: Array<{ time: number; value: number }> = []
  const lower: Array<{ time: number; value: number }> = []
  for (let i = 0; i < bars.length; i++) {
    const m = means[i]
    const s = stds[i]
    if (m == null || s == null) continue
    mid.push({ time: bars[i].time, value: m })
    upper.push({ time: bars[i].time, value: m + mult * s })
    lower.push({ time: bars[i].time, value: m - mult * s })
  }
  return { mid, upper, lower }
}
