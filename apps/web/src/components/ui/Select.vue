<script setup lang="ts">
import { computed, ref, watch } from "vue"
import {
  SelectContent,
  SelectIcon,
  SelectItem,
  SelectItemIndicator,
  SelectItemText,
  SelectPortal,
  SelectRoot,
  SelectTrigger,
  SelectValue,
  SelectViewport,
} from "radix-vue"
import { Check, ChevronDown } from "lucide-vue-next"
import { cn } from "@/lib/utils"

export type SelectOption = {
  value: string
  label: string
  disabled?: boolean
}

const props = withDefaults(
  defineProps<{
    modelValue?: string | number | null
    options: SelectOption[]
    placeholder?: string
    disabled?: boolean
    class?: string
    /** Эмитить Number вместо строки (таймфреймы и т.п.) */
    number?: boolean
  }>(),
  {
    placeholder: "Выберите…",
    disabled: false,
    number: false,
  },
)

const emit = defineEmits<{
  "update:modelValue": [string | number]
  change: [string | number]
}>()

/** Локальный string-state для Radix — стабильнее, чем computed v-model. */
const inner = ref<string | undefined>(undefined)

watch(
  () => props.modelValue,
  (v) => {
    if (v == null || v === "") {
      inner.value = undefined
      return
    }
    const next = String(v)
    if (inner.value !== next) inner.value = next
  },
  { immediate: true },
)

watch(inner, (v, prev) => {
  if (v == null || v === prev) return
  // значение должно быть из списка (иначе Radix сбрасывает на undefined)
  const hit = props.options.some((o) => o.value === v)
  if (!hit) return
  const out: string | number = props.number ? Number(v) : v
  if (String(props.modelValue ?? "") === String(out)) return
  emit("update:modelValue", out)
  emit("change", out)
})

const selectedLabel = computed(() => {
  const hit = props.options.find((o) => o.value === inner.value)
  return hit?.label
})
</script>

<template>
  <div :class="cn('block w-full', props.class)">
    <SelectRoot v-model="inner" :disabled="disabled">
      <SelectTrigger
        class="glass-inset group flex h-10 w-full items-center justify-between gap-2 rounded-xl px-3 text-left text-sm text-foreground outline-none transition-colors hover:bg-black/5 focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50 data-[placeholder]:text-muted-foreground dark:hover:bg-white/10"
        :aria-label="placeholder"
      >
        <SelectValue :placeholder="placeholder" as-child>
          <span class="min-w-0 flex-1 truncate">
            {{ selectedLabel || placeholder }}
          </span>
        </SelectValue>
        <SelectIcon as-child>
          <ChevronDown
            class="h-4 w-4 shrink-0 text-muted-foreground transition-transform group-data-[state=open]:rotate-180"
          />
        </SelectIcon>
      </SelectTrigger>

      <SelectPortal>
        <SelectContent
          class="z-[120] max-h-80 min-w-[var(--radix-select-trigger-width)] overflow-hidden rounded-xl border border-border bg-popover p-1 text-popover-foreground shadow-xl backdrop-blur-xl data-[state=open]:animate-in data-[state=closed]:animate-out data-[state=closed]:fade-out-0 data-[state=open]:fade-in-0 data-[state=closed]:zoom-out-95 data-[state=open]:zoom-in-95"
          position="popper"
          :side-offset="6"
          :collision-padding="8"
        >
          <SelectViewport class="max-h-80 p-0.5">
            <SelectItem
              v-for="opt in options"
              :key="opt.value"
              :value="opt.value"
              :disabled="opt.disabled"
              class="relative flex w-full cursor-pointer select-none items-center rounded-lg py-2 pl-8 pr-3 text-sm outline-none data-[disabled]:pointer-events-none data-[highlighted]:bg-black/5 data-[state=checked]:bg-primary/10 data-[disabled]:opacity-40 dark:data-[highlighted]:bg-white/12 dark:data-[state=checked]:bg-white/10"
            >
              <span class="absolute left-2 flex h-4 w-4 items-center justify-center">
                <SelectItemIndicator>
                  <Check class="h-3.5 w-3.5 text-primary" />
                </SelectItemIndicator>
              </span>
              <SelectItemText class="truncate">
                {{ opt.label }}
              </SelectItemText>
            </SelectItem>
          </SelectViewport>
        </SelectContent>
      </SelectPortal>
    </SelectRoot>
  </div>
</template>
