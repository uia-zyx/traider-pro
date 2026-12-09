<script setup lang="ts">
import { computed, onMounted, ref, shallowRef } from "vue"
import { RefreshCw, Trash2 } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Badge from "@/components/ui/Badge.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import { api, type ModelInfo } from "@/lib/api"

const models = shallowRef<ModelInfo[]>([])
const selected = ref("")
const metrics = shallowRef<Record<string, unknown> | null>(null)
const error = ref("")
const deleting = ref(false)

const current = computed(() => models.value.find((m) => m.id === selected.value))

function holdoutAuc(m?: ModelInfo) {
  const h = m?.holdout as Record<string, unknown> | undefined
  const n = Number(h?.auc)
  return Number.isFinite(n) ? n : undefined
}

async function refresh() {
  error.value = ""
  try {
    models.value = await api.listModels()
    if (!selected.value && models.value[0]) {
      selected.value = models.value[0].id
      await loadMetrics()
    }
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  }
}

async function loadMetrics() {
  if (!selected.value) return
  const res = await api.getModelMetrics(selected.value)
  metrics.value = res.metrics
}

async function pick(id: string) {
  selected.value = id
  await loadMetrics()
}

async function remove(id: string) {
  if (!window.confirm("Удалить выбранную модель? Это действие нельзя отменить.")) return
  deleting.value = true
  error.value = ""
  try {
    await api.deleteModel(id)
    selected.value = ""
    metrics.value = null
    await refresh()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    deleting.value = false
  }
}

onMounted(refresh)
</script>

<template>
  <div class="mx-auto flex w-full max-w-4xl flex-col gap-2">
    <Panel title="Checkpoints">
      <template #actions>
        <Button variant="ghost" size="icon" @click="refresh"><RefreshCw class="h-4 w-4" /></Button>
      </template>
      <p v-if="error" class="mb-2 text-sm text-destructive">{{ error }}</p>
      <div class="divide-y divide-border">
        <button
          v-for="m in models"
          :key="m.id"
          type="button"
          class="flex w-full items-center justify-between gap-3 py-2.5 text-left text-sm hover:bg-muted/30"
          :class="selected === m.id ? 'text-primary' : ''"
          @click="pick(m.id)"
        >
          <span class="min-w-0">
            <span class="font-medium">{{ m.name }}</span>
            <span class="mt-0.5 block truncate text-[11px] text-muted-foreground">{{ m.id }}</span>
            <span v-if="m.tickers?.length" class="mt-1 block text-[11px] text-muted-foreground">
              {{ m.tickers.slice(0, 8).join(', ') }}{{ m.tickers.length > 8 ? '…' : '' }}
            </span>
          </span>
          <span class="flex shrink-0 flex-col items-end gap-1">
            <Badge variant="secondary">{{ m.backend || 'alpha' }}</Badge>
            <span class="desk-num text-[11px] text-muted-foreground">
              AUC {{ holdoutAuc(m)?.toFixed(3) ?? '—' }}
            </span>
          </span>
        </button>
        <p v-if="!models.length" class="py-6 text-sm text-muted-foreground">Пусто — обучите на Пайплайне</p>
      </div>
    </Panel>

    <Panel v-if="current" :title="current.name">
      <template #actions>
        <Button variant="destructive" size="sm" :disabled="deleting" @click="remove(selected)">
          <Trash2 class="h-3.5 w-3.5" /> {{ deleting ? 'Удаление…' : 'Удалить' }}
        </Button>
      </template>
      <p class="mb-3 text-[11px] text-muted-foreground">
        {{ current.feature_version || 'features' }} · {{ current.n_features ?? '—' }} feats
      </p>
      <div class="mb-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Stat label="Holdout AUC" :value="holdoutAuc(current)?.toFixed(3)" />
        <Stat label="CV AUC" :value="current.cv_auc_mean != null ? Number(current.cv_auc_mean).toFixed(3) : '—'" />
        <Stat label="Тикеры" :value="current.tickers?.length ?? '—'" />
        <Stat label="Size" :value="`${(current.size / 1024).toFixed(0)} KB`" />
      </div>
      <pre class="max-h-72 overflow-auto rounded-md border border-border bg-muted/20 p-3 font-mono text-[10px] text-muted-foreground">{{ JSON.stringify(metrics || current.meta, null, 2) }}</pre>
    </Panel>
  </div>
</template>
