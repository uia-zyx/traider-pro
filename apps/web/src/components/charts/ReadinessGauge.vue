<script setup lang="ts">
import { computed } from "vue"
import { readinessTone } from "@/lib/labQuality"

const props = defineProps<{
  score: number
  label: string
  detail?: string
}>()

const clamped = computed(() => Math.max(0, Math.min(100, Math.round(props.score || 0))))
const tone = computed(() => readinessTone(clamped.value))
const color = computed(() =>
  tone.value === "buy" ? "#16a34a" : tone.value === "sell" ? "#dc2626" : "#ca8a04",
)
const dash = computed(() => {
  const r = 54
  const c = 2 * Math.PI * r
  const filled = (clamped.value / 100) * c
  return `${filled} ${c}`
})
</script>

<template>
  <div class="flex items-center gap-4" data-testid="readiness-gauge">
    <div class="relative h-28 w-28 shrink-0">
      <svg viewBox="0 0 128 128" class="h-full w-full -rotate-90">
        <circle cx="64" cy="64" r="54" fill="none" stroke="currentColor" stroke-width="10" class="text-muted/30" />
        <circle
          cx="64"
          cy="64"
          r="54"
          fill="none"
          :stroke="color"
          stroke-width="10"
          stroke-linecap="round"
          :stroke-dasharray="dash"
        />
      </svg>
      <div class="absolute inset-0 flex flex-col items-center justify-center rotate-0">
        <span class="text-2xl font-semibold tabular-nums" :style="{ color }">{{ clamped }}</span>
        <span class="text-[10px] uppercase tracking-wide text-muted-foreground">/ 100</span>
      </div>
    </div>
    <div class="min-w-0">
      <p class="text-sm font-medium" :style="{ color }">Готовность · {{ label }}</p>
      <p class="mt-1 text-xs leading-relaxed text-muted-foreground">{{ detail }}</p>
    </div>
  </div>
</template>
