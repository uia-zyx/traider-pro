<script setup lang="ts">
import { computed } from "vue"
import { cn } from "@/lib/utils"

const props = withDefaults(
  defineProps<{
    variant?: "default" | "secondary" | "outline" | "success" | "warn" | "destructive"
    class?: string
  }>(),
  { variant: "default" },
)

const classes = computed(() =>
  cn(
    "inline-flex items-center rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide",
    {
      "border-transparent bg-primary/15 text-primary": props.variant === "default",
      "border-transparent bg-secondary text-secondary-foreground": props.variant === "secondary",
      "border-border text-muted-foreground": props.variant === "outline",
      "border-transparent bg-success/15 text-success": props.variant === "success",
      "border-transparent bg-warn/15 text-warn": props.variant === "warn",
      "border-transparent bg-destructive/15 text-destructive": props.variant === "destructive",
    },
    props.class,
  ),
)
</script>

<template>
  <div :class="classes"><slot /></div>
</template>
