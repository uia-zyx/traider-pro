<script setup lang="ts">
import { onBeforeUnmount, ref, shallowRef } from "vue"
import Button from "@/components/ui/Button.vue"
import { api } from "@/lib/api"
import { num, toNum } from "@/lib/format"

const props = defineProps<{ modelId: string; tickers?: string[] }>()
const rows = shallowRef<Array<Record<string, unknown>>>([])
const error = ref("")
const busy = ref(false)
const loaded = ref(false)
let disposed = false

async function load() {
  error.value = ""
  busy.value = true
  rows.value = []
  try {
    const report = await api.scoreCatalogModel(props.modelId, { tickers: props.tickers?.length ? props.tickers : undefined })
    if (disposed) return
    rows.value = Array.isArray(report.rows) ? report.rows as Array<Record<string, unknown>> : []
    loaded.value = true
  } catch (e) {
    if (!disposed) error.value = e instanceof Error ? e.message : String(e)
  } finally {
    if (!disposed) busy.value = false
  }
}

onBeforeUnmount(() => { disposed = true })
</script>

<template>
  <section class="space-y-2 rounded-lg border border-border p-3" data-testid="trade-note-diagnostics">
    <div class="flex flex-wrap items-center justify-between gap-2">
      <h2 class="text-sm font-medium">Снимок сигнала NoteTorch</h2>
      <Button size="sm" variant="outline" :disabled="busy" @click="load">
        {{ busy ? 'Рассчитываем…' : 'Рассчитать сигнал' }}
      </Button>
    </div>
    <p v-if="error" role="alert" class="text-xs text-destructive">{{ error }}</p>
    <p v-else-if="loaded && !rows.length" class="text-xs text-muted-foreground">Снимок не содержит позиций.</p>
    <ul v-if="rows.length" class="divide-y divide-border" data-testid="trade-note-signals">
      <li v-for="row in rows" :key="String(row.ticker)" class="grid grid-cols-3 gap-3 py-1 text-sm">
        <span class="font-medium">{{ row.ticker }}</span>
        <span>{{ Number(row.score) > 0 ? 'Лонг' : Number(row.score) < 0 ? 'Шорт' : 'Вне позиции' }}</span>
        <span class="text-right text-muted-foreground">{{ num(toNum(row.close), 2) }}</span>
      </li>
    </ul>
  </section>
</template>
