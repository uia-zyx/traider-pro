<script setup lang="ts">
import { computed } from "vue"
import { cn } from "@/lib/utils"

const props = withDefaults(
  defineProps<{
    variant?: "default" | "secondary" | "outline" | "ghost" | "destructive" | "buy" | "sell"
    size?: "default" | "sm" | "lg" | "icon"
    type?: "button" | "submit" | "reset"
    disabled?: boolean
    class?: string
  }>(),
  { variant: "default", size: "default", type: "button", disabled: false },
)

const classes = computed(() =>
  cn(
    "inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-md text-sm font-medium tracking-tight transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-45",
    {
      "bg-primary text-primary-foreground hover:bg-primary/90": props.variant === "default",
      "bg-secondary text-secondary-foreground hover:bg-secondary/80": props.variant === "secondary",
      "border border-border bg-transparent hover:bg-muted/60": props.variant === "outline",
      "hover:bg-muted/50": props.variant === "ghost",
      "bg-destructive text-destructive-foreground hover:bg-destructive/90":
        props.variant === "destructive",
      "bg-buy text-white shadow-sm hover:opacity-90": props.variant === "buy",
      "bg-sell text-white shadow-sm hover:opacity-90": props.variant === "sell",
      "h-9 px-3.5": props.size === "default",
      "h-8 rounded-md px-2.5 text-xs": props.size === "sm",
      "h-10 px-5": props.size === "lg",
      "h-8 w-8": props.size === "icon",
    },
    props.class,
  ),
)
</script>

<template>
  <button :type="type" :disabled="disabled" :class="classes">
    <slot />
  </button>
</template>
