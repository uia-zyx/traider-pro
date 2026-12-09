<script setup lang="ts">
import { computed, onMounted, ref, shallowRef, watch } from "vue"
import { RouterLink } from "vue-router"
import { ArrowDownRight, ArrowRight, ArrowUpRight, CandlestickChart, FlaskConical, Layers, Network } from "lucide-vue-next"
import JobStrip from "@/components/desk/JobStrip.vue"
import { api, request, type RlLeaderboard } from "@/lib/api"
import { money, num, pct, toNum } from "@/lib/format"
import type { LabQuality } from "@/lib/labQuality"
import { useJobsStore } from "@/stores/jobs"

type NoteSummary = { holdout?: { ret?: number; sharpe?: number; n_days?: number; max_dd?: number } }
const jobs = useJobsStore()
const alpha = shallowRef<LabQuality["summary"] | null>(null)
const note = shallowRef<NoteSummary | null>(null)
const rl = shallowRef<RlLeaderboard["portfolio"] | null>(null)
const account = shallowRef<Record<string, unknown> | null>(null)
const loading = ref(true)
const unavailable = ref(false)

const latestNote = computed(() => jobs.jobs
  .filter((job) => job.type === "train_note_torch" && job.status === "completed")
  .sort((a, b) => b.created_at.localeCompare(a.created_at))[0]?.id)

watch(latestNote, async (id, _, invalidate) => {
  const controller = new AbortController()
  invalidate(() => controller.abort())
  note.value = null
  if (!id) return
  try {
    note.value = await request<NoteSummary>(`/api/jobs/${encodeURIComponent(id)}/result`, { signal: controller.signal })
  } catch {
    // Older runs may not have a persisted report.
  }
}, { immediate: true })

onMounted(async () => {
  const queries = await Promise.allSettled([
    api.labQuality().then((result) => { alpha.value = result.summary ?? null }),
    api.rlLeaderboard().then((result) => { rl.value = result.portfolio ?? null }),
    api.liveStatus().then((result) => { account.value = result }),
  ])
  unavailable.value = queries.some((result) => result.status === "rejected")
  loading.value = false
})

const accountMode = computed(() => {
  const state = account.value
  if (!state?.connected) return "Счёт не подключён"
  const mode = state.trading_mode ?? state.mode
  if (mode === "virtual" || mode === "paper") return "Виртуальный счёт"
  if (mode === "real" || mode === "bcs") return "Счёт БКС"
  return "Режим без брокера"
})

const studies = computed(() => [
  {
    key: "note",
    title: "Умная модель",
    detail: "NoteTorch · портфель из выбранных акций",
    to: { name: "lab", query: { algo: "note_torch", step: "4" } },
    icon: Layers,
    sharpe: note.value?.holdout?.sharpe,
    lowerLabel: "Доходность",
    lowerValue: pct(note.value?.holdout?.ret),
    count: note.value?.holdout?.n_days,
    maxDd: note.value?.holdout?.max_dd,
    status: null,
  },
  {
    key: "alpha",
    title: "Ранжирование акций",
    detail: "LightGBM · последовательные тестовые окна",
    to: { name: "lab", query: { algo: "alpha", step: "4" } },
    icon: FlaskConical,
    sharpe: alpha.value?.oos_sharpe,
    lowerLabel: "Торговых дней",
    lowerValue: num(alpha.value?.oos_days, 0),
    count: alpha.value?.oos_days,
    maxDd: null,
    status: null,
  },
  {
    key: "rl",
    title: "Обучение RL",
    detail: "Политики по отдельным акциям",
    to: { name: "lab", query: { algo: "rl", step: "4" } },
    icon: Network,
    sharpe: rl.value?.ok ? rl.value.sharpe : undefined,
    lowerLabel: "Доходность",
    lowerValue: pct(rl.value?.ok ? rl.value.ret : undefined),
    count: rl.value?.n_days,
    maxDd: rl.value?.ok ? rl.value.max_dd : undefined,
    status: rl.value?.ok === false ? "Портфель не прошёл отбор" : null,
  },
])
</script>

<template>
  <div class="mx-auto w-full max-w-[1320px] space-y-6 pb-8" data-testid="research-desk">
    <header class="grid gap-3 md:grid-cols-[minmax(0,1.8fr)_minmax(0,1fr)]">
      <section class="rounded-xl border border-border bg-card px-5 py-5 sm:px-7 sm:py-6">
        <h1 class="text-2xl font-semibold tracking-tight sm:text-3xl">Торговый стол</h1>
        <p class="mt-2 max-w-lg text-sm text-muted-foreground">
          Выберите акции, обучите модель и проверьте результат после издержек.
        </p>
        <div class="mt-5 flex flex-wrap gap-2.5">
          <RouterLink
            :to="{ name: 'lab', query: { algo: 'note_torch', step: '1' } }"
            class="inline-flex min-h-11 items-center gap-2 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary/85 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
            data-testid="home-open-lab"
          >
            Обучить модель <ArrowRight class="size-4" aria-hidden="true" />
          </RouterLink>
          <RouterLink
            to="/compare"
            class="inline-flex min-h-11 items-center rounded-lg border border-border px-4 py-2 text-sm font-medium hover:bg-muted focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
          >Сравнить стратегии</RouterLink>
        </div>
      </section>
      <section class="flex flex-col justify-between rounded-xl border border-border bg-card p-5">
        <div class="flex items-start gap-3">
          <CandlestickChart class="mt-0.5 size-5 shrink-0 text-muted-foreground" aria-hidden="true" />
          <div class="min-w-0">
            <h2 class="text-sm font-medium">Торговый счёт</h2>
            <p class="mt-1 text-xs text-muted-foreground">{{ loading && !account ? "Загрузка…" : accountMode }}</p>
            <p v-if="account?.connected" class="mt-2 text-2xl font-semibold tabular-nums">{{ money(toNum(account.equity)) }}</p>
          </div>
        </div>
        <RouterLink to="/trade" class="mt-4 inline-flex w-fit items-center gap-1.5 text-sm font-medium text-primary hover:underline">
          Открыть терминал <ArrowUpRight class="size-4" aria-hidden="true" />
        </RouterLink>
      </section>
    </header>

    <JobStrip />

    <section aria-labelledby="desk-results">
      <div class="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <h2 id="desk-results" class="text-lg font-semibold">Отложенные тесты</h2>
        <RouterLink to="/models" class="text-sm text-primary hover:underline">Каталог моделей</RouterLink>
      </div>
      <p v-if="unavailable" class="mb-3 text-xs text-muted-foreground" role="status">Часть данных пока недоступна.</p>
      <div class="grid gap-3 md:grid-cols-3">
        <RouterLink
          v-for="item in studies" :key="item.key" :to="item.to"
          class="group flex min-h-40 flex-col rounded-xl border border-border bg-card p-4 transition-colors hover:border-primary/60 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
        >
          <div class="flex items-start justify-between gap-2">
            <div class="flex min-w-0 items-center gap-2">
              <component :is="item.icon" class="size-4 shrink-0 text-primary" aria-hidden="true" />
              <h3 class="text-sm font-semibold">{{ item.title }}</h3>
            </div>
            <ArrowUpRight class="size-4 shrink-0 text-muted-foreground group-hover:text-primary" aria-hidden="true" />
          </div>
          <p class="mt-1 text-xs text-muted-foreground">{{ item.detail }}</p>
          <dl v-if="item.sharpe != null" class="mt-4 grid grid-cols-2 gap-3 tabular-nums">
            <div>
              <dt class="text-xs text-muted-foreground">Sharpe</dt>
              <dd class="mt-1 text-lg font-semibold">{{ num(item.sharpe) }}</dd>
            </div>
            <div>
              <dt class="text-xs text-muted-foreground">{{ item.lowerLabel }}</dt>
              <dd class="mt-1 text-lg font-semibold">{{ item.lowerValue }}</dd>
            </div>
          </dl>
          <p v-else class="mt-4 text-sm text-muted-foreground">{{ item.status || (loading ? "Загрузка…" : "Нет отчёта") }}</p>
          <p v-if="item.maxDd != null" class="mt-2 inline-flex items-center gap-1 text-xs text-muted-foreground">
            <ArrowDownRight class="size-3" aria-hidden="true" /> Просадка {{ pct(item.maxDd) }}
            <span v-if="item.count">· {{ item.count }} дней</span>
          </p>
        </RouterLink>
      </div>
    </section>
  </div>
</template>
