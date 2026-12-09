<script setup lang="ts">
import { computed } from "vue"
import { cn } from "@/lib/utils"

const props = withDefaults(
  defineProps<{
    value?: number | null
    indeterminate?: boolean
    class?: string
    label?: string
  }>(),
  { value: 0, indeterminate: false },
)

const pct = computed(() => {
  if (props.value == null || Number.isNaN(props.value)) return 0
  return Math.max(0, Math.min(100, props.value))
})
</script>

<template>
  <div :class="cn('space-y-1.5', props.class)">
    <div v-if="label" class="flex items-center justify-between text-xs text-muted-foreground">
      <span>{{ label }}</span>
      <span v-if="!indeterminate">{{ Math.round(pct) }}%</span>
    </div>
    <div class="relative h-2.5 w-full overflow-hidden rounded-full bg-secondary">
      <div
        v-if="indeterminate"
        class="absolute inset-y-0 w-1/3 animate-[progress-slide_1.2s_ease-in-out_infinite] rounded-full bg-primary"
      />
      <div
        v-else
        class="h-full rounded-full bg-primary transition-[width] duration-500 ease-out"
        :style="{ width: `${pct}%` }"
      />
    </div>
  </div>
</template>

<style scoped>
@keyframes progress-slide {
  0% {
    left: -35%;
  }
  100% {
    left: 100%;
  }
}
</style>
