<script setup lang="ts">
import { computed, ref } from "vue"
import { ChevronDown, ChevronUp, Square } from "lucide-vue-next"
import Badge from "@/components/ui/Badge.vue"
import Button from "@/components/ui/Button.vue"
import { summarizeJobLogs } from "@/lib/jobLog"
import { jobStatusLabel, jobTypeLabel } from "@/lib/jobPresentation"
import type { JobType } from "@/lib/api"
import { useJobsStore } from "@/stores/jobs"

const props = defineProps<{ jobTypes?: readonly JobType[] }>()
const jobs = useJobsStore()
const open = ref(false)
const stopping = ref(false)
const job = computed(() => {
  const current = jobs.running ?? jobs.active
  return current && (!props.jobTypes || props.jobTypes.includes(current.type)) ? current : null
})
const running = computed(() => !!job.value && job.value.id === jobs.running?.id)
const error = computed(() => props.jobTypes && !job.value ? null : jobs.error)
const summary = computed(() => summarizeJobLogs(job.value?.id === jobs.activeId ? jobs.logLines : []))

async function stop() {
  if (!running.value || !job.value || stopping.value) return
  stopping.value = true
  try {
    await jobs.stop(job.value.id)
  } finally {
    stopping.value = false
  }
}

const pctDone = computed(() => {
  const p = summary.value.progress
  if (!p || !p.total) return null
  return Math.min(100, Math.round((p.current / p.total) * 100))
})
</script>

<template>
  <div v-if="job || error" class="rounded-md border border-border bg-muted/20 px-2.5 py-2" data-testid="job-strip">
    <div v-if="job" class="flex items-center gap-2">
      <Badge :variant="job.status === 'failed' ? 'destructive' : running ? 'warn' : 'secondary'" class="shrink-0 normal-case tracking-normal">
        {{ jobTypeLabel[job.type] ?? job.type }} · {{ jobStatusLabel[job.status] }}
      </Badge>
      <p class="min-w-0 flex-1 truncate text-xs text-foreground/90" role="status">{{ running ? summary.status : "" }}</p>
      <Button v-if="running" :disabled="stopping" variant="ghost" size="sm" class="h-7 shrink-0 px-2 text-xs" @click="stop">
        <Square class="h-3 w-3" /> Стоп
      </Button>
    </div>

    <div v-if="running && pctDone != null" class="mt-1.5">
      <div class="mb-0.5 flex justify-between text-[10px] text-muted-foreground">
        <span>
          Агент {{ summary.progress?.current }}/{{ summary.progress?.total }}
          <template v-if="summary.progress?.ticker"> · {{ summary.progress.ticker }}</template>
        </span>
        <span>{{ pctDone }}%</span>
      </div>
      <div class="h-1 overflow-hidden rounded-full bg-muted">
        <div class="h-full rounded-full bg-primary/80 transition-[width] duration-300" :style="{ width: `${pctDone}%` }" />
      </div>
    </div>

    <button
      v-if="summary.recent.length"
      type="button"
      class="mt-1.5 flex items-center gap-1 text-[10px] text-muted-foreground hover:text-foreground"
      data-testid="job-log-toggle"
      @click="open = !open"
    >
      <ChevronUp v-if="open" class="h-3 w-3" />
      <ChevronDown v-else class="h-3 w-3" />
      {{ open ? 'Скрыть журнал' : `Журнал · ${summary.recent.length}` }}
    </button>
    <ul
      v-if="open"
      class="mt-1 max-h-28 space-y-0.5 overflow-auto rounded border border-border/60 bg-background/80 px-2 py-1.5 font-sans text-[11px] leading-snug text-muted-foreground"
      data-testid="job-log-list"
    >
      <li v-for="(line, i) in summary.recent" :key="i" class="truncate">{{ line }}</li>
    </ul>

    <p v-if="job?.status === 'failed' && job.error" class="mt-1.5 text-xs text-destructive" role="alert">{{ job.error }}</p>
    <p v-if="error" class="mt-1.5 text-xs text-destructive" role="alert">{{ error }}</p>
  </div>
</template>
