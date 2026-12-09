<script setup lang="ts">
import { cn } from "@/lib/utils"

defineProps<{ class?: string; type?: string; modelValue?: string | number; placeholder?: string; disabled?: boolean }>()
const emit = defineEmits<{ "update:modelValue": [string] }>()
</script>

<template>
  <input
    :type="type || 'text'"
    :value="modelValue"
    :placeholder="placeholder"
    :disabled="disabled"
    :class="
      cn(
        'flex h-8 w-full rounded-md border border-input bg-muted/30 px-2.5 py-1.5 text-sm desk-num ring-offset-background file:border-0 file:bg-transparent file:text-sm file:font-medium placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50',
        $props.class,
      )
    "
    @input="emit('update:modelValue', ($event.target as HTMLInputElement).value)"
  />
</template>
