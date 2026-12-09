<script setup lang="ts">
import { cn } from "@/lib/utils"

defineProps<{ class?: string; modelValue?: string; rows?: number; placeholder?: string; disabled?: boolean }>()
const emit = defineEmits<{ "update:modelValue": [string] }>()
</script>

<template>
  <textarea
    :value="modelValue"
    :rows="rows || 6"
    :placeholder="placeholder"
    :disabled="disabled"
    :class="
      cn(
        'flex min-h-[80px] w-full rounded-md border border-input bg-background px-3 py-2 font-mono text-sm ring-offset-background placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50',
        $props.class,
      )
    "
    @input="emit('update:modelValue', ($event.target as HTMLTextAreaElement).value)"
  />
</template>
