<script setup lang="ts">
defineProps<{
  label: string
  tip: string
}>()
</script>

<template>
  <span class="group/hint relative inline-flex max-w-full items-center gap-1 text-muted-foreground">
    <span class="truncate">{{ label }}</span>
    <button
      type="button"
      class="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-full border border-border/80 text-[10px] font-semibold leading-none text-muted-foreground transition-colors hover:border-primary/40 hover:text-foreground"
      :aria-label="tip"
      tabindex="-1"
    >
      ?
    </button>
    <span
      role="tooltip"
      class="pointer-events-none absolute bottom-[calc(100%+6px)] left-0 z-[90] w-56 rounded-lg border border-border bg-popover px-2.5 py-2 text-left text-[11px] leading-snug text-popover-foreground opacity-0 shadow-lg transition-opacity duration-150 group-hover/hint:opacity-100 group-focus-within/hint:opacity-100"
    >
      {{ tip }}
    </span>
  </span>
</template>
