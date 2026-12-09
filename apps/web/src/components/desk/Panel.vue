<script setup lang="ts">
import { cn } from "@/lib/utils"

defineProps<{
  title?: string
  class?: string
  bodyClass?: string
}>()
</script>

<template>
  <section :class="cn('desk-panel flex min-h-0 flex-col overflow-hidden', $props.class)">
    <header
      v-if="title || $slots.actions"
      class="flex shrink-0 items-center justify-between gap-2 border-b border-border px-3 py-2"
    >
      <p class="text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">
        <slot name="title">{{ title }}</slot>
      </p>
      <div class="flex items-center gap-1.5">
        <slot name="actions" />
      </div>
    </header>
    <div :class="cn('min-h-0 flex-1 p-3', bodyClass)">
      <slot />
    </div>
  </section>
</template>
