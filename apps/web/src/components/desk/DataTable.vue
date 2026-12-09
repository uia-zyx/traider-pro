<script setup lang="ts">
import { cn } from "@/lib/utils"

defineProps<{
  columns: Array<{ key: string; label: string; align?: "left" | "right" | "center"; class?: string }>
  rows: Array<Record<string, unknown>>
  empty?: string
  dense?: boolean
  class?: string
  maxHeight?: string
}>()

const emit = defineEmits<{ rowClick: [Record<string, unknown>] }>()
</script>

<template>
  <div :class="cn('overflow-auto', $props.class)" :style="maxHeight ? { maxHeight } : undefined">
    <table class="w-full text-left">
      <thead class="sticky top-0 z-[1] bg-[hsl(var(--panel))] text-[10px] uppercase tracking-wide text-muted-foreground shadow-[inset_0_-1px_0_hsl(var(--panel-edge))]">
        <tr>
          <th
            v-for="c in columns"
            :key="c.key"
            class="px-2 py-1.5 font-medium"
            :class="[
              c.align === 'right' ? 'text-right' : c.align === 'center' ? 'text-center' : 'text-left',
              c.class,
            ]"
          >
            {{ c.label }}
          </th>
        </tr>
      </thead>
      <tbody>
        <tr
          v-for="(row, i) in rows"
          :key="i"
          class="border-t border-border/60 hover:bg-muted/40"
          :class="dense ? 'text-[11px]' : 'text-xs'"
          @click="emit('rowClick', row)"
        >
          <td
            v-for="c in columns"
            :key="c.key"
            class="px-2 py-1.5 desk-num"
            :class="[
              c.align === 'right' ? 'text-right' : c.align === 'center' ? 'text-center' : 'text-left',
              c.class,
            ]"
          >
            <slot :name="`cell-${c.key}`" :row="row" :value="row[c.key]">
              {{ row[c.key] ?? '—' }}
            </slot>
          </td>
        </tr>
      </tbody>
    </table>
    <p v-if="!rows.length" class="px-2 py-6 text-center text-xs text-muted-foreground">
      {{ empty || 'Пусто' }}
    </p>
  </div>
</template>
