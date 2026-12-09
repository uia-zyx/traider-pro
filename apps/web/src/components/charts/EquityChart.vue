<script setup lang="ts">
import LwChart from "./LwChart.vue"

defineProps<{
  equity: number[]
  times?: number[]
  height?: number
  class?: string
  lineColor?: string
}>()
</script>

<template>
  <LwChart
    mode="line"
    :values="equity"
    :times="times"
    :height="height ?? 280"
    :line-color="lineColor"
    :class="$props.class"
    :indicators="false"
  />
</template>
