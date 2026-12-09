<script setup lang="ts">
import { computed, ref } from "vue"
import { Play, RotateCcw } from "lucide-vue-next"
import TickerPicker from "@/components/TickerPicker.vue"
import Panel from "@/components/desk/Panel.vue"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import Select from "@/components/ui/Select.vue"
import { TRAIN_INTERVALS, fetchIntervalForTrain } from "@/lib/trainWizard"
import { useRlStore } from "@/stores/rl"
import { api } from "@/lib/api"

const rl = useRlStore()
const props = defineProps<{ loading: boolean; tickers?: string[] }>()
const fetching = ref(false)
const historyMessage = ref("")
const historyError = ref("")

async function fetchHistory() {
  fetching.value = true
  historyMessage.value = ""
  historyError.value = ""
  try {
    const result = await api.fetchTickers(rl.settings.tickers, {
      interval: fetchInterval.value,
      lookback_days: rl.settings.lookbackDays,
      source: "moex",
    })
    const failed = result.results.filter((item) => !item.ok)
    if (failed.length) historyError.value = failed.map((item) => `${item.ticker} · ${item.error ?? "свечи недоступны"}`).join(", ")
    else historyMessage.value = `Свечи сохранены для ${result.results.length} тикеров.`
  } catch (error) {
    historyError.value = (error as Error).message
  } finally {
    fetching.value = false
  }
}

async function resetSettings() {
  await rl.loadDefaults()
  if (props.tickers) rl.settings.tickers = [...props.tickers]
}
const intervalOptions = TRAIN_INTERVALS.map((i) => ({ value: String(i.minutes), label: i.label }))
const fetchInterval = computed(() => fetchIntervalForTrain(rl.settings.intervalMinutes))
const fields = [
  { key: "lookbackDays", label: "История, дней", min: 60, step: 1 },
  { key: "valMonths", label: "Валидация, месяцев", min: 1, step: 1 },
  { key: "holdoutMonths", label: "Итоговый тест, месяцев", min: 1, step: 1 },
  { key: "perTicker", label: "Агентов на тикер", min: 1, step: 1 },
  { key: "timestepsScale", label: "Множитель шагов", min: 0.05, step: "any" },
  { key: "nEnvs", label: "Сред на агента", min: 1, step: 1 },
] as const
const basicFields = fields.filter((field) => field.key !== "valMonths" && field.key !== "timestepsScale" && field.key !== "nEnvs")
const advancedFields = fields.filter((field) => field.key === "valMonths" || field.key === "timestepsScale" || field.key === "nEnvs")
const executionFields = [
  { key: "feePercent", label: "Комиссия, %", max: 100 },
  { key: "slippagePercent", label: "Проскальзывание, %", max: 66.66 },
  { key: "borrowPercent", label: "Заём для лонга, % годовых", max: 100 },
  { key: "shortPercent", label: "Заём для шорта, % годовых", max: 100 },
] as const
</script>

<template>
  <Panel title="Новый запуск">
    <form class="space-y-4" @submit.prevent="rl.startSweep()">
      <fieldset :disabled="props.loading || rl.busy" class="min-w-0 space-y-4">
        <div class="grid grid-cols-2 gap-3 md:grid-cols-3">
          <label v-for="field in basicFields" :key="field.key" class="space-y-1 text-xs text-muted-foreground">
            <span>{{ field.label }}</span>
            <Input
              v-model.number="rl.settings[field.key]"
              type="number"
              required
              :min="field.min"
              :step="field.step"
              :data-testid="`rl-${field.key}`"
            />
          </label>
          <label class="space-y-1 text-xs text-muted-foreground">
            <span>Размер бара</span>
            <Select
              v-model="rl.settings.intervalMinutes"
              number
              placeholder="Размер бара"
              :options="intervalOptions"
              :disabled="props.loading || rl.busy"
            />
          </label>
        </div>
        <div v-if="props.tickers" class="space-y-2 rounded-md border border-border p-3">
          <p class="break-words text-sm">{{ props.tickers.join(", ") || "Бумаги не выбраны" }}</p>
          <Button type="button" size="sm" variant="outline" :disabled="fetching || !props.tickers.length" @click="fetchHistory">
            {{ fetching ? "Загружаем…" : "Загрузить свечи для RL" }}
          </Button>
          <p v-if="historyError" class="text-xs text-destructive" role="alert">{{ historyError }}</p>
          <p v-else-if="historyMessage" class="text-xs text-muted-foreground" role="status">{{ historyMessage }}</p>
        </div>
        <TickerPicker
          v-else
          :key="fetchInterval"
          v-model="rl.settings.tickers"
          :auto-defaults="false"
          :auto-fetch="false"
          :lookback-days="Number(rl.settings.lookbackDays) || 900"
          :interval="fetchInterval"
          hint="Для выбранных бумаг нужны свечи в локальном кэше. Недостающие можно скачать здесь."
        />
        <details class="rounded-md border border-border px-3 py-2">
          <summary class="cursor-pointer text-sm font-medium">Расширенные параметры RL</summary>
          <div class="mt-3 grid grid-cols-2 gap-3">
            <label v-for="field in advancedFields" :key="field.key" class="space-y-1 text-xs text-muted-foreground">
              <span>{{ field.label }}</span>
              <Input v-model.number="rl.settings[field.key]" type="number" required :min="field.min" :step="field.step" :data-testid="`rl-${field.key}`" />
            </label>
          </div>
          <div class="mt-3">
          <label class="flex items-center gap-2 text-sm">
            <input v-model="rl.settings.useAlpha" type="checkbox" class="rounded border-border" />
            Добавить признаки alpha
          </label>
          </div>
          <p class="mt-3 text-xs font-medium text-muted-foreground">Торговые издержки</p>
          <div class="mt-3 grid grid-cols-2 gap-3">
            <label v-for="field in executionFields" :key="field.key" class="space-y-1 text-xs text-muted-foreground">
              <span>{{ field.label }}</span>
              <Input v-model.number="rl.settings[field.key]" type="number" min="0" :max="field.max" step="any" required />
            </label>
          </div>
        </details>
      </fieldset>
      <p v-if="!props.loading && rl.validationError" class="text-xs text-muted-foreground">
        {{ rl.validationError }}
      </p>
      <p v-if="rl.settingsError" class="text-xs text-destructive" role="alert">{{ rl.settingsError }}</p>
      <p v-if="!props.loading && !rl.validationError" class="text-xs text-muted-foreground">
        К запуску · {{ rl.settings.tickers.length }} тикеров · {{ rl.settings.tickers.length * rl.settings.perTicker }} агентов
      </p>
      <div class="flex flex-wrap gap-2">
        <Button type="submit" :disabled="props.loading || rl.busy || fetching || Boolean(rl.validationError)" data-testid="rl-start">
          <Play class="h-4 w-4" /> Запустить обучение
        </Button>
        <Button type="button" variant="outline" :disabled="props.loading || rl.busy" @click="resetSettings">
          <RotateCcw class="h-4 w-4" /> Сбросить параметры
        </Button>
      </div>
    </form>
  </Panel>
</template>
