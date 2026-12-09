<script setup lang="ts">
import { computed, ref } from "vue"
import { Play } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import { PORTFOLIO_RL_ALGORITHM, portfolioJobTickers, portfolioTickers, portfolioUniverseError, isPortfolioRlJob, matchesPortfolioTickers } from "@/lib/portfolioRl"
import { jobStatusLabel } from "@/lib/jobPresentation"
import { useJobsStore } from "@/stores/jobs"

const props = defineProps<{ tickers: string[] }>()
const emit = defineEmits<{ pickTickers: [] }>()
const jobs = useJobsStore()
const epochs = ref<number | string>("")
const submitting = ref(false)
const error = ref("")
const universeError = computed(() => portfolioUniverseError(props.tickers))
const epochError = computed(() => epochs.value === "" || (Number.isInteger(epochs.value) && Number(epochs.value) >= 6 && Number(epochs.value) <= 100) ? "" : "Укажите целое число эпох от 6 до 100.")
const latest = computed(() => jobs.jobs.find((job) => isPortfolioRlJob(job) && matchesPortfolioTickers(portfolioJobTickers(job), props.tickers)))

async function start() {
  if (submitting.value || jobs.running || universeError.value || epochError.value) return
  submitting.value = true
  error.value = ""
  try {
    const parameters = { tickers: portfolioTickers(props.tickers), ...(epochs.value === "" ? {} : { epochs: Number(epochs.value) }) }
    await jobs.start("train_sdk", { algorithm_id: PORTFOLIO_RL_ALGORITHM, parameters })
  } catch (issue) {
    error.value = issue instanceof Error ? issue.message : String(issue)
  } finally {
    submitting.value = false
  }
}
</script>

<template>
  <form class="space-y-3" @submit.prevent="start">
    <p class="text-xs text-muted-foreground">Один запуск обучает модель сразу на всём списке. Политика оценивает акции совместно и может оставить портфель без позиций.</p>
    <p v-if="universeError" class="text-xs text-muted-foreground" role="status">
      {{ universeError }} <button type="button" class="text-primary underline" @click="emit('pickTickers')">Выбрать акции</button>
    </p>
    <p v-if="latest" class="text-xs text-muted-foreground" role="status">Последняя задача для этого списка · {{ jobStatusLabel[latest.status] }}</p>
    <details class="rounded-md border border-border px-3 py-2">
      <summary class="cursor-pointer text-xs font-medium">Дополнительные параметры</summary>
      <label class="mt-2 block max-w-48 text-xs text-muted-foreground">
        Число эпох
        <Input v-model.number="epochs" type="number" min="6" max="100" step="1" placeholder="24 по умолчанию" class="mt-1" data-testid="portfolio-rl-epochs" />
      </label>
      <p v-if="epochError" class="mt-2 text-xs text-destructive" role="alert">{{ epochError }}</p>
    </details>
    <Button size="sm" type="submit" :disabled="submitting || !!jobs.running || !!universeError || !!epochError" data-testid="portfolio-rl-start">
      <Play class="h-3.5 w-3.5" /> {{ submitting ? "Запускаем…" : "Обучить портфельную RL‑модель" }}
    </Button>
    <p v-if="error" class="text-xs text-destructive" role="alert">{{ error }}</p>
  </form>
</template>
