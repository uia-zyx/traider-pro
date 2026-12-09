<script setup lang="ts">
import { computed } from "vue"
import { RouterLink } from "vue-router"
import Badge from "@/components/ui/Badge.vue"
import type { ModelCatalogEntry } from "@/lib/api"
import { formatModelFinished, modelAlgorithmLabel, modelReportLocation, modelStatusLabel, modelStatusTone } from "@/lib/modelCatalog"

const props = defineProps<{
  modelId: string
  models: ModelCatalogEntry[]
  loading: boolean
  disabled: boolean
}>()
const emit = defineEmits<{ select: [id: string] }>()

const selected = computed(() => props.models.find((entry) => entry.id === props.modelId))
function percent(value?: number | null) {
  return typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "—"
}

</script>

<template>
  <section class="grid gap-2 rounded-lg border border-border bg-card/60 px-3 py-2" aria-label="Модель">
    <label class="grid gap-1 text-xs font-medium sm:max-w-md">
      Модель
      <select
        class="h-9 min-w-0 rounded-md border border-input bg-background px-2 text-sm"
        data-testid="trade-model-select"
        :value="selected?.id ?? ''"
        :disabled="loading || disabled"
        @change="emit('select', ($event.target as HTMLSelectElement).value)"
      >
        <option value="">{{ loading ? 'Загрузка моделей…' : 'Выберите модель' }}</option>
        <option v-for="entry in models" :key="entry.id" :value="entry.id">
          {{ entry.name }} · {{ modelAlgorithmLabel[entry.kind] }} · {{ modelStatusLabel[entry.status] }}
        </option>
      </select>
    </label>
    <div v-if="selected" class="grid gap-2" data-testid="trade-model-detail">
      <div class="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
        <Badge :variant="modelStatusTone[selected.status]">{{ modelStatusLabel[selected.status] }}</Badge>
        <span>{{ modelAlgorithmLabel[selected.kind] }}</span>
        <span v-if="selected.finished_at">{{ formatModelFinished(selected.finished_at) }}</span>
        <RouterLink v-if="selected.job_id" :to="modelReportLocation(selected)" class="text-primary underline-offset-2 hover:underline">
          Отчёт обучения
        </RouterLink>
      </div>
      <p v-if="selected.tickers?.length" class="break-words text-xs text-muted-foreground">{{ selected.tickers.join(' · ') }}</p>
      <dl v-if="selected.holdout" class="flex flex-wrap gap-x-5 gap-y-1 text-xs" aria-label="Метрики holdout">
        <div class="flex gap-1">
          <dt class="text-muted-foreground">Доходность holdout</dt>
          <dd class="desk-num">{{ percent(selected.holdout.ret) }}</dd>
        </div>
        <div class="flex gap-1">
          <dt class="text-muted-foreground">Sharpe</dt>
          <dd class="desk-num">{{ typeof selected.holdout.sharpe === 'number' ? selected.holdout.sharpe.toFixed(2) : '—' }}</dd>
        </div>
        <div class="flex gap-1">
          <dt class="text-muted-foreground">Просадка</dt>
          <dd class="desk-num">{{ percent(selected.holdout.max_dd) }}</dd>
        </div>
      </dl>
      <p v-if="selected.reason" class="text-xs text-muted-foreground">{{ selected.reason }}</p>
    </div>
    <p v-else-if="!loading && !models.length" class="text-xs text-muted-foreground">
      Сохранённые модели появятся после обучения.
    </p>
  </section>
</template>
