<script setup lang="ts">
import { computed } from "vue"
import EquityChart from "@/components/charts/EquityChart.vue"
import BarStripChart from "@/components/charts/BarStripChart.vue"
import { formatSharpe } from "@/lib/labQuality"

const props = defineProps<{
  foldRets: number[]
  foldTags?: string[]
  foldTimes?: number[]
  foldSharpes?: number[]
  oosSharpe?: number | null
  height?: number
}>()

const h = computed(() => props.height ?? 220)

/** Cumulative equity from sequential test periods (start = 1.0). */
const equity = computed(() => {
  let e = 1
  return (props.foldRets || []).map((r) => {
    const x = Number(r)
    e *= 1 + (Number.isFinite(x) ? x : 0)
    return e
  })
})

const tip = computed(() => {
  if (props.oosSharpe != null && Number.isFinite(props.oosSharpe)) {
    return `Sharpe Alpha вне обучения ${formatSharpe(props.oosSharpe)}`
  }
  return "Историческая кривая walk-forward"
})
</script>

<template>
  <div class="flex h-full min-h-0 flex-col gap-2" data-testid="train-wf-time-chart">
    <p class="px-0.5 text-[10px] text-muted-foreground">{{ tip }}</p>
    <EquityChart
      v-if="equity.length"
      :equity="equity"
      :times="foldTimes?.length === equity.length ? foldTimes : undefined"
      :height="Math.max(140, h - (foldSharpes?.length ? 90 : 0))"
      line-color="#0d9488"
    />
    <p v-else class="py-12 text-center text-xs text-muted-foreground">
      Нет walk-forward кривой — обучите rank-alpha в Лаборатории
    </p>
    <div v-if="foldSharpes?.length">
      <p class="mb-0.5 text-[10px] uppercase tracking-wide text-muted-foreground">
        Sharpe по периодам
      </p>
      <BarStripChart
        :values="foldSharpes"
        :labels="foldTags || []"
        diverging
        :height="72"
        :format="(v) => v.toFixed(2)"
      />
    </div>
  </div>
</template>
