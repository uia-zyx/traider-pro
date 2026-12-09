<script setup lang="ts">
import type { Candle } from "@/lib/api"
import LwChart, { type ChartBarClick, type ChartScoreMarker, type ChartTrade } from "./LwChart.vue"

defineProps<{
  candles: Candle[]
  height?: number
  class?: string
  indicators?: boolean
  lockRightEdge?: boolean
  scoreMarkers?: ChartScoreMarker[]
  trades?: ChartTrade[]
  ticker?: string
  cursorScorePct?: number | null
}>()

const emit = defineEmits<{
  "bar-click": [ChartBarClick]
}>()
</script>

<template>
  <LwChart
    mode="ohlc"
    :candles="candles"
    :height="height ?? 360"
    :class="$props.class"
    :indicators="indicators !== false"
    :lock-right-edge="lockRightEdge"
    :score-markers="scoreMarkers"
    :trades="trades"
    :ticker="ticker"
    :cursor-score-pct="cursorScorePct"
    @bar-click="emit('bar-click', $event)"
  />
</template>
