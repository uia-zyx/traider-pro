<script setup lang="ts">
import { computed } from "vue"

const props = defineProps<{
  values: number[]
  labels?: string[]
  height?: number
  /** positive=green/negative=red; otherwise single color */
  diverging?: boolean
  color?: string
  format?: (v: number) => string
}>()

const h = computed(() => props.height ?? 160)
const maxAbs = computed(() => {
  const xs = props.values.filter((v) => Number.isFinite(v))
  if (!xs.length) return 1
  return Math.max(1e-9, ...xs.map((v) => Math.abs(v)))
})

function barColor(v: number): string {
  if (!props.diverging) return props.color || "#3b82f6"
  return v >= 0 ? "#16a34a" : "#dc2626"
}

function barHeight(v: number): number {
  return Math.max(2, (Math.abs(v) / maxAbs.value) * (h.value - 28))
}
</script>

<template>
  <div v-if="values.length" class="w-full" :style="{ height: `${h}px` }">
    <div class="flex h-full items-end gap-0.5 overflow-hidden px-0.5">
      <div
        v-for="(v, i) in values"
        :key="i"
        class="group relative flex min-w-0 flex-1 flex-col items-center justify-end"
        :title="`${labels?.[i] ?? i}: ${format ? format(v) : v.toFixed(2)}`"
      >
        <div
          class="w-full max-w-[18px] rounded-t-sm transition-opacity group-hover:opacity-90"
          :style="{ height: `${barHeight(v)}px`, background: barColor(v) }"
        />
      </div>
    </div>
  </div>
  <p v-else class="py-10 text-center text-xs text-muted-foreground">Нет данных фолдов</p>
</template>
