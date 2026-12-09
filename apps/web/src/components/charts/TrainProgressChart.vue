<script setup lang="ts">
import { computed } from "vue"
import LwChart from "./LwChart.vue"
import type { TrainAgentPoint } from "@/lib/jobLog"

const props = defineProps<{
  points: TrainAgentPoint[]
  height?: number
  /** val = validation return, test = holdout/test return */
  metric?: "val" | "test"
}>()

const series = computed(() => {
  const vals: number[] = []
  const ts: number[] = []
  props.points.forEach((p, i) => {
    const v = props.metric === "test" ? p.testRet : p.valRet
    if (v == null || !Number.isFinite(v)) return
    vals.push(v * 100)
    ts.push(i + 1)
  })
  return { vals, ts }
})

const lineColor = computed(() => (props.metric === "test" ? "#0d9488" : "#3b82f6"))
</script>

<template>
  <div class="relative">
    <LwChart
      v-if="series.vals.length"
      mode="line"
      :values="series.vals"
      :times="series.ts"
      :height="height ?? 200"
      :line-color="lineColor"
      :indicators="false"
    />
    <p v-else class="py-10 text-center text-xs text-muted-foreground">
      Точки появятся по мере завершения агентов
    </p>
  </div>
</template>
