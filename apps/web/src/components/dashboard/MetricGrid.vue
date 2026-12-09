<script setup lang="ts">
defineProps<{
  items: Array<{ label: string; value: string; hint?: string; accent?: boolean }>
}>()
</script>

<template>
  <div class="grid grid-cols-2 gap-2 sm:grid-cols-4 sm:gap-3">
    <div
      v-for="(it, i) in items"
      :key="i"
      class="glass-inset rounded-xl p-3"
      :class="it.accent ? 'border-primary/30' : ''"
    >
      <p class="text-xs text-muted-foreground">{{ it.label }}</p>
      <p class="mt-1 text-lg font-semibold tracking-tight sm:text-xl">{{ it.value }}</p>
      <p v-if="it.hint" class="mt-0.5 text-[11px] text-muted-foreground">{{ it.hint }}</p>
    </div>
  </div>
</template>
