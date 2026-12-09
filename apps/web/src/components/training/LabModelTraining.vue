<script setup lang="ts">
import { computed, ref, watch } from "vue"
import { Play } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import { LAB_ALGORITHMS, labTrainingAlgorithm, matchesPortfolioTickers, portfolioJobTickers, portfolioTickers, portfolioUniverseError, type LabAlgorithm } from "@/lib/portfolioRl"
import { jobStatusLabel } from "@/lib/jobPresentation"
import { TRAINING_RUN_NAME_LIMIT, trainingRunName, trainingRunNameError, trainingRunTime } from "@/lib/trainingRuns"
import { useJobsStore } from "@/stores/jobs"

const props = defineProps<{ tickers: string[]; algorithm: LabAlgorithm }>()
const emit = defineEmits<{ pickTickers: [] }>()
const jobs = useJobsStore()
const runName = ref("")
const epochs = ref<number | string>("")
const holdoutMonths = ref<number | string>(12)
const submitting = ref(false)
const error = ref("")
const model = computed(() => LAB_ALGORITHMS[props.algorithm])
const note = computed(() => props.algorithm === "note_torch")
const universeError = computed(() => portfolioUniverseError(props.tickers, props.algorithm))
const nameError = computed(() => trainingRunNameError(runName.value))
const parametersError = computed(() => {
  if (note.value) return Number.isInteger(holdoutMonths.value) && Number(holdoutMonths.value) > 0 ? "" : "Укажите целое число месяцев от 1."
  return epochs.value === "" || (Number.isInteger(epochs.value) && Number(epochs.value) >= 6 && Number(epochs.value) <= 100) ? "" : "Укажите целое число эпох от 6 до 100."
})
const latest = computed(() => jobs.jobs.find((job) => labTrainingAlgorithm(job) === props.algorithm && matchesPortfolioTickers(portfolioJobTickers(job), props.tickers)))

watch(() => props.algorithm, () => { error.value = "" })

async function start() {
  if (submitting.value || jobs.running || universeError.value || nameError.value || parametersError.value) return
  submitting.value = true
  error.value = ""
  try {
    const parameters = {
      tickers: portfolioTickers(props.tickers),
      ...(note.value ? { holdout_months: Number(holdoutMonths.value) } : epochs.value === "" ? {} : { epochs: Number(epochs.value) }),
    }
    const name = runName.value.trim()
    await jobs.start("train_sdk", { algorithm_id: model.value.id, parameters, ...(name ? { name } : {}) })
  } catch (issue) {
    error.value = issue instanceof Error ? issue.message : String(issue)
  } finally {
    submitting.value = false
  }
}
</script>

<template>
  <form class="space-y-3" @submit.prevent="start">
    <p class="text-xs text-muted-foreground">
      {{ note ? "Прогон использует выбранные акции. Итоговый отчёт привязан к этому списку и отложенному периоду." : "Один запуск обучает модель сразу на всём списке. Политика оценивает акции совместно и может оставить портфель без позиций." }}
    </p>
    <p v-if="universeError" class="text-xs text-muted-foreground" role="status">
      {{ universeError }} <button type="button" class="text-primary underline" @click="emit('pickTickers')">Выбрать акции</button>
    </p>
    <p v-if="latest" class="text-xs text-muted-foreground" role="status" data-testid="lab-training-status">
      {{ trainingRunName(latest, model.title) }} · {{ latest.finished_at ? trainingRunTime(latest) : jobStatusLabel[latest.status] }}
    </p>
    <label class="block max-w-sm text-xs text-muted-foreground">
      Имя прогона <span class="font-normal">(необязательно, до {{ TRAINING_RUN_NAME_LIMIT }} символов)</span>
      <Input v-model="runName" placeholder="Например, MOEX · декабрь" class="mt-1" data-testid="lab-run-name" :disabled="submitting" />
    </label>
    <p v-if="nameError" class="text-xs text-destructive" role="alert">{{ nameError }}</p>
    <details class="rounded-md border border-border px-3 py-2">
      <summary class="cursor-pointer text-xs font-medium">Дополнительные параметры</summary>
      <label v-if="note" class="mt-2 block max-w-48 text-xs text-muted-foreground">
        Отложенный тест, месяцев
        <Input v-model.number="holdoutMonths" type="number" min="1" step="1" class="mt-1" data-testid="note-holdout-months" :disabled="submitting" />
      </label>
      <label v-else class="mt-2 block max-w-48 text-xs text-muted-foreground">
        Число эпох
        <Input v-model.number="epochs" type="number" min="6" max="100" step="1" placeholder="24 по умолчанию" class="mt-1" data-testid="portfolio-rl-epochs" :disabled="submitting" />
      </label>
      <p v-if="parametersError" class="mt-2 text-xs text-destructive" role="alert">{{ parametersError }}</p>
    </details>
    <Button size="sm" type="submit" :disabled="submitting || !!jobs.running || !!universeError || !!nameError || !!parametersError" :data-testid="note ? 'note-start' : 'portfolio-rl-start'">
      <Play class="h-3.5 w-3.5" /> {{ submitting ? "Запускаем…" : note ? "Обучить NoteTorch" : "Обучить портфельную RL‑модель" }}
    </Button>
    <p v-if="error" class="text-xs text-destructive" role="alert">{{ error }}</p>
  </form>
</template>
