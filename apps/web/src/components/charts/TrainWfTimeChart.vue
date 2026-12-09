<script setup lang="ts">
import { computed } from "vue"
import EquityChart from "@/components/charts/EquityChart.vue"
import BarStripChart from "@/components/charts/BarStripChart.vue"
import { formatSharpe } from "@/lib/labQuality"

const props = defineProps<{
  foldRets: number[]
  foldTags?: string[]
  foldSharpes?: number[]
  meanSharpe?: number | null
  blendSharpe?: number | null
  height?: number
}>()

const h = computed(() => props.height ?? 220)

/** Cumulative equity from monthly WF returns (start = 1.0). */
const equity = computed(() => {
  let e = 1
  return (props.foldRets || []).map((r) => {
    const x = Number(r)
    e *= 1 + (Number.isFinite(x) ? x : 0)
    return e
  })
})

const times = computed(() =>
  (props.foldTags || []).map((tag, i) => {
    const raw = tag.length === 7 ? `${tag}-01T00:00:00Z` : tag
    const ms = Date.parse(raw)
    return Number.isFinite(ms) ? Math.floor(ms / 1000) : i + 1
  }),
)

const tip = computed(() => {
  const blend = props.blendSharpe
  const mean = props.meanSharpe
  if (blend != null && Number.isFinite(blend)) {
    return `Blend Sharpe ${formatSharpe(blend)}${mean != null ? ` · alpha ${formatSharpe(mean)}` : ""}`
  }
  if (mean != null && Number.isFinite(mean)) return `WF Sharpe ${formatSharpe(mean)}`
  return "Кривая накопленной доходности по тестовым месяцам nested WF"
})
</script>

<template>
  <div class="flex h-full min-h-0 flex-col gap-2" data-testid="train-wf-time-chart">
    <p class="px-0.5 text-[10px] text-muted-foreground">{{ tip }}</p>
    <EquityChart
      v-if="equity.length"
      :equity="equity"
      :times="times.length === equity.length ? times : undefined"
      :height="Math.max(140, h - (foldSharpes?.length ? 90 : 0))"
      line-color="#0d9488"
    />
    <p v-else class="py-12 text-center text-xs text-muted-foreground">
      Нет walk-forward кривой — обучите rank-alpha в Лаборатории
    </p>
    <div v-if="foldSharpes?.length">
      <p class="mb-0.5 text-[10px] uppercase tracking-wide text-muted-foreground">
        Sharpe по месяцам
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
