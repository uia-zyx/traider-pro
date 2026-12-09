<script setup lang="ts">
import LwChart, { type ChartTrade } from "./LwChart.vue"

export type TradeMarker = ChartTrade & {
  ticker: string
  weight: number
  delta: number
  price: number
  equity?: number
  ret?: number
}

export type SeriesBar = {
  time: number
  open: number
  high: number
  low: number
  close: number
  volume?: number
}

defineProps<{
  bars: SeriesBar[]
  trades: TradeMarker[]
  ticker: string
  height?: number
  class?: string
}>()
</script>

<template>
  <LwChart
    mode="ohlc"
    :candles="bars"
    :trades="trades"
    :ticker="ticker"
    :height="height ?? 360"
    :class="$props.class"
    indicators
  />
</template>
