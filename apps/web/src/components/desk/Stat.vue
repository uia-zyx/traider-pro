<script setup lang="ts">
import { cn } from "@/lib/utils"

defineProps<{
  label: string
  value?: string | number | null
  hint?: string
  tone?: "default" | "buy" | "sell" | "muted"
  class?: string
}>()
</script>

<template>
  <div :class="cn('min-w-0', $props.class)">
    <p class="text-[10px] font-medium uppercase tracking-[0.12em] text-muted-foreground">{{ label }}</p>
    <p
      class="desk-num mt-0.5 truncate text-lg font-semibold tracking-tight"
      :class="{
        'text-foreground': !tone || tone === 'default',
        buy: tone === 'buy',
        sell: tone === 'sell',
        'text-muted-foreground': tone === 'muted',
      }"
    >
      {{ value ?? '—' }}
    </p>
    <p v-if="hint" class="mt-0.5 truncate text-[10px] text-muted-foreground">{{ hint }}</p>
  </div>
</template>
