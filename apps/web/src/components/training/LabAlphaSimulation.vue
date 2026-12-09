<script setup lang="ts">
import { computed, ref, shallowRef, watch } from "vue"
import { RouterLink } from "vue-router"
import { Play, RefreshCw } from "lucide-vue-next"
import Stat from "@/components/desk/Stat.vue"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import Select from "@/components/ui/Select.vue"
import { api, type ModelInfo } from "@/lib/api"
import { num, pct } from "@/lib/format"

const props = defineProps<{ active: boolean; tickers: string[]; lookbackDays: number }>()
const emit = defineEmits<{ completed: [run: { id: string; modelId: string; tickers: string[] }] }>()
const dateFormatter = new Intl.DateTimeFormat("sv-SE", { timeZone: "Europe/Moscow", year: "numeric", month: "2-digit", day: "2-digit" })
const now = new Date()
const sixMonthsAgo = new Date(now)
sixMonthsAgo.setUTCMonth(sixMonthsAgo.getUTCMonth() - 6)
const from = ref(dateFormatter.format(sixMonthsAgo))
const to = ref(dateFormatter.format(now))
const leverage = ref(1)
const autoLeverage = ref(false)
const running = ref(false)
const loadingModels = ref(false)
const error = ref("")
const modelsError = ref("")
const runId = ref("")
const metrics = shallowRef<Record<string, unknown> | null>(null)
const models = shallowRef<ModelInfo[]>([])
const modelId = ref("")
const model = computed(() => models.value.find((entry) => entry.id === modelId.value))
const modelOptions = computed(() => models.value.map((entry) => ({ value: entry.id, label: entry.name || entry.id })))
const metric = (key: string) => {
  const value = metrics.value?.[key]
  return typeof value === "number" ? value : null
}

async function loadModels() {
  if (loadingModels.value) return
  loadingModels.value = true
  modelsError.value = ""
  try {
    models.value = await api.listModels("alpha")
    if (!model.value) modelId.value = models.value[0]?.id ?? ""
  } catch (issue) {
    modelsError.value = issue instanceof Error ? issue.message : String(issue)
  } finally {
    loadingModels.value = false
  }
}

async function runSimulation() {
  if (running.value || !model.value || props.tickers.length < 2) return
  error.value = ""
  if (!from.value || !to.value || from.value > to.value) {
    error.value = "Дата окончания должна быть не раньше даты начала."
    return
  }
  if (!autoLeverage.value && (!Number.isFinite(leverage.value) || leverage.value < 1 || leverage.value > 50)) {
    error.value = "Укажите плечо от 1× до 50×."
    return
  }
  const selectedModel = model.value
  const tickers = [...props.tickers]
  running.value = true
  runId.value = ""
  metrics.value = null
  try {
    const result = await api.autoLiveSimulate({
      date_from: from.value,
      date_to: to.value,
      model: selectedModel.path || selectedModel.id,
      tickers,
      signal: "alpha",
      lookback_days: props.lookbackDays,
      auto_leverage: autoLeverage.value,
      leverage: autoLeverage.value ? undefined : leverage.value,
    })
    runId.value = result.run_id || ""
    metrics.value = result.metrics ?? null
    if (runId.value && result.ok !== false) emit("completed", { id: runId.value, modelId: selectedModel.id, tickers })
  } catch (issue) {
    error.value = issue instanceof Error ? issue.message : String(issue)
  } finally {
    running.value = false
  }
}

watch(() => props.active, (active) => {
  if (active) void loadModels()
}, { immediate: true })
</script>

<template>
  <form class="space-y-3" @submit.prevent="runSimulation">
    <p class="text-xs text-muted-foreground">
      Проверьте сохранённую модель на своих датах. Для оценки вне обучения используйте результаты walk-forward.
    </p>
    <div class="flex items-end gap-2">
      <label class="min-w-0 flex-1 text-xs text-muted-foreground">
        Сохранённая модель LightGBM
        <Select v-model="modelId" :options="modelOptions" class="mt-1" placeholder="Выберите модель" :disabled="running || loadingModels || !models.length" />
      </label>
      <Button type="button" size="icon" variant="outline" class="h-10 w-10 shrink-0" aria-label="Обновить список моделей" :disabled="loadingModels || running" @click="loadModels">
        <RefreshCw class="h-4 w-4" />
      </Button>
    </div>
    <p v-if="modelsError" class="text-xs text-destructive" role="alert">{{ modelsError }}</p>
    <p v-else-if="loadingModels" class="text-xs text-muted-foreground" role="status">Загружаем модели…</p>
    <p v-else-if="!models.length" class="text-xs text-muted-foreground">Обучите LightGBM, чтобы запустить симуляцию.</p>
    <div class="grid grid-cols-1 gap-2 min-[360px]:grid-cols-2">
      <label class="min-w-0 text-xs text-muted-foreground">
        Начало
        <Input v-model="from" type="date" class="mt-1 min-w-0" data-testid="lab-sim-from" required :disabled="running" />
      </label>
      <label class="min-w-0 text-xs text-muted-foreground">
        Окончание
        <Input v-model="to" type="date" class="mt-1 min-w-0" data-testid="lab-sim-to" required :disabled="running" />
      </label>
    </div>
    <details class="rounded-md border border-border px-3 py-2">
      <summary class="cursor-pointer text-xs font-medium">Плечо · {{ autoLeverage ? "автоматически" : `${leverage}×` }}</summary>
      <div class="mt-2 flex flex-wrap items-end gap-3">
        <label class="space-y-1 text-xs text-muted-foreground">
          <span>Фиксированное плечо</span>
          <Input v-model.number="leverage" type="number" min="1" max="50" step="0.1" :disabled="autoLeverage || running" />
        </label>
        <label class="flex items-center gap-2 py-1 text-sm">
          <input v-model="autoLeverage" type="checkbox" :disabled="running" />
          Подбирать автоматически
        </label>
      </div>
    </details>
    <p v-if="tickers.length < 2" class="text-xs text-muted-foreground">Выберите хотя бы две бумаги на первом шаге.</p>
    <Button size="sm" type="submit" :disabled="running || !model || tickers.length < 2" data-testid="lab-sim-run">
      <Play class="h-3.5 w-3.5" /> {{ running ? "Считаем…" : "Запустить симуляцию" }}
    </Button>
    <p v-if="error" class="text-xs text-destructive" role="alert">{{ error }}</p>
    <div v-if="metrics" class="grid grid-cols-2 gap-2 sm:grid-cols-4">
      <Stat label="Доходность" :value="pct(metric('ret'))" />
      <Stat label="Sharpe" :value="num(metric('sharpe'))" />
      <Stat label="Макс. просадка" :value="pct(metric('max_dd'))" />
      <Stat label="Сделок" :value="num(metric('n_trades'), 0)" />
    </div>
    <RouterLink v-if="runId" :to="{ path: '/sim', query: { id: runId } }" class="inline-block text-sm text-primary hover:underline">
      Открыть отчёт симуляции
    </RouterLink>
  </form>
</template>
