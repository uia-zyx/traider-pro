<script setup lang="ts">
import { computed } from "vue"
import { pct } from "@/lib/format"
import type { TrailingYear } from "@/lib/labQuality"

const props = defineProps<{ metrics?: TrailingYear | null; indicative?: boolean }>()
const status = computed(() => {
  const year = props.metrics
  if (!year) return "Нужен полный год вне обучения"
  if (props.indicative) return "Расчёт по отдельным стратегиям"
  return year.ret > 5 && year.max_dd >= -1e-10 ? "Цель достигнута в тесте" : "Цель не достигнута"
})
</script>

<template>
  <section class="rounded-md border border-border px-3 py-2 text-xs" aria-label="Годовая цель">
    <div class="flex flex-wrap justify-between gap-2">
      <span class="text-muted-foreground">Цель за 12 месяцев · доходность &gt;500% и просадка 0%</span>
      <strong>{{ status }}</strong>
    </div>
    <p v-if="metrics" class="mt-1 tabular-nums text-muted-foreground">
      {{ metrics.start }} — {{ metrics.end }} · {{ metrics.n_days }} дней ·
      доходность {{ pct(metrics.ret, 2) }} · максимальная просадка {{ pct(metrics.max_dd, 2) }}
    </p>
  </section>
</template>
