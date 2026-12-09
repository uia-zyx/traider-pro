<script setup lang="ts">
import { computed, onMounted, ref, shallowRef } from "vue"
import { RouterLink, useRoute } from "vue-router"
import { RefreshCw, Trash2 } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Badge from "@/components/ui/Badge.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import { api, type ModelCatalogEntry } from "@/lib/api"
import { num, pct } from "@/lib/format"
import {
  formatModelFinished, modelAlgorithmLabel, modelReportLocation, modelStatusLabel, modelStatusTone,
} from "@/lib/modelCatalog"

const route = useRoute()
const models = shallowRef<ModelCatalogEntry[]>([])
const selected = ref(typeof route.query.model === "string" ? route.query.model : "")
const loading = ref(false)
const deleting = ref(false)
const error = ref("")
const current = computed(() => models.value.find((model) => model.id === selected.value))

async function refresh() {
  loading.value = true
  error.value = ""
  try {
    models.value = await api.listModelCatalog()
    if (!selected.value && models.value[0]) selected.value = models.value[0].id
  } catch (issue) {
    error.value = issue instanceof Error ? issue.message : String(issue)
  } finally {
    loading.value = false
  }
}

async function remove(model: ModelCatalogEntry) {
  if (!window.confirm(`Удалить файл модели «${model.name}»?`)) return
  deleting.value = true
  try {
    await api.deleteModel(model.id)
    selected.value = ""
    await refresh()
  } catch (issue) {
    error.value = issue instanceof Error ? issue.message : String(issue)
  } finally {
    deleting.value = false
  }
}

onMounted(refresh)
</script>

<template>
  <div class="mx-auto grid w-full max-w-5xl gap-3 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
    <Panel title="Каталог моделей">
      <template #actions>
        <Button type="button" variant="ghost" size="icon" aria-label="Обновить модели" :disabled="loading" @click="refresh">
          <RefreshCw class="size-4" />
        </Button>
      </template>
      <p v-if="error" class="mb-2 text-sm text-destructive" role="alert">{{ error }}</p>
      <p v-if="loading && !models.length" class="text-sm text-muted-foreground" role="status">Загружаем модели…</p>
      <div v-else-if="models.length" class="max-h-[34rem] divide-y divide-border overflow-auto" data-testid="model-catalog">
        <button
          v-for="model in models" :key="model.id" type="button"
          class="flex w-full items-start justify-between gap-2 px-2 py-2.5 text-left text-sm hover:bg-muted/30"
          :class="selected === model.id ? 'bg-primary/10' : ''" :aria-pressed="selected === model.id"
          @click="selected = model.id"
        >
          <span class="min-w-0">
            <span class="block break-words font-medium">{{ model.name }}</span>
            <span class="mt-1 block text-xs text-muted-foreground">{{ modelAlgorithmLabel[model.kind] }} · {{ formatModelFinished(model.finished_at) || 'Время недоступно' }}</span>
          </span>
          <Badge class="shrink-0" :variant="modelStatusTone[model.status]">{{ modelStatusLabel[model.status] }}</Badge>
        </button>
      </div>
      <p v-else class="text-sm text-muted-foreground">
        Сохранённые модели появятся после обучения. <RouterLink class="text-primary underline-offset-2 hover:underline" to="/lab">Открыть Лабораторию</RouterLink>
      </p>
    </Panel>

    <Panel v-if="current" :title="current.name" data-testid="model-catalog-detail">
      <div class="space-y-3">
        <div class="flex flex-wrap gap-2 text-xs text-muted-foreground">
          <span>{{ modelAlgorithmLabel[current.kind] }}</span>
          <time v-if="formatModelFinished(current.finished_at)" :datetime="current.finished_at ?? undefined">
            Завершён {{ formatModelFinished(current.finished_at) }}
          </time>
        </div>
        <p v-if="current.tickers?.length" class="break-words text-xs text-muted-foreground">{{ current.tickers.join(", ") }}</p>
        <div v-if="current.holdout" class="grid grid-cols-3 gap-2">
          <Stat label="Доходность" :value="pct(current.holdout.ret)" />
          <Stat label="Sharpe" :value="num(current.holdout.sharpe)" />
          <Stat label="Макс. просадка" :value="pct(current.holdout.max_dd)" />
        </div>
        <p v-if="current.reason" class="text-sm text-muted-foreground">{{ current.reason }}</p>
        <div class="flex flex-wrap gap-x-4 gap-y-2 text-sm">
          <RouterLink v-if="current.job_id" :to="modelReportLocation(current)" class="text-primary hover:underline">Открыть отчёт</RouterLink>
          <RouterLink v-if="current.capabilities.manual" :to="{ path: '/trade', query: { mode: 'manual', model: current.id } }" class="text-primary hover:underline">Выбрать в терминале</RouterLink>
          <RouterLink v-if="current.capabilities.auto" :to="{ path: '/trade', query: { mode: 'auto', model: current.id } }" class="text-primary hover:underline">Настроить автоторговлю</RouterLink>
        </div>
        <details v-if="!current.job_id" class="text-xs text-muted-foreground">
          <summary class="cursor-pointer">Файл модели</summary>
          <div class="mt-2 flex flex-wrap items-center justify-between gap-2">
            <code class="break-all">{{ current.id }}</code>
            <Button type="button" variant="outline" size="sm" :disabled="deleting" @click="remove(current)">
              <Trash2 class="size-3.5" /> Удалить файл
            </Button>
          </div>
        </details>
      </div>
    </Panel>
    <Panel v-else-if="selected && !loading" title="Модель недоступна">
      <p class="text-sm text-muted-foreground">Выберите модель из каталога.</p>
    </Panel>
  </div>
</template>
