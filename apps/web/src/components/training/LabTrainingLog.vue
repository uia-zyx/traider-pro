<script setup lang="ts">
import { computed } from "vue"
import Panel from "@/components/desk/Panel.vue"
import TrainProgressChart from "@/components/charts/TrainProgressChart.vue"
import { summarizeJobLogs } from "@/lib/jobLog"
import { useJobsStore } from "@/stores/jobs"

const props = defineProps<{ algo: "alpha" | "note_torch"; cvRankIcs?: number[] }>()
const jobs = useJobsStore()
const matching = computed(() => {
  const type = jobs.active?.type
  return props.algo === "note_torch" ? type === "train_note_torch" : type === "train_alpha_rank" || type === "nested_wf_rank"
})
const lines = computed(() => matching.value ? jobs.logLines.slice(-40) : [])
const points = computed(() => matching.value && props.algo === "note_torch" ? summarizeJobLogs(jobs.logLines).points.filter((point) => point.kind === "note") : [])
</script>

<template>
  <Panel :title="`Журнал · ${algo === 'note_torch' ? 'NoteTorch' : 'LightGBM'}`">
    <div class="space-y-3" data-testid="lab-training-log">
      <div v-if="points.length">
        <p class="mb-1 text-xs text-muted-foreground">Доходность на валидации по контрольным точкам</p>
        <TrainProgressChart :points="points" metric="val" :height="170" />
      </div>
      <p v-if="algo === 'alpha' && cvRankIcs?.length" class="text-xs text-muted-foreground">
        Rank IC при обучении · {{ cvRankIcs.map((value) => value.toFixed(3)).join(" · ") }}
      </p>
      <pre v-if="lines.length" class="max-h-44 overflow-auto rounded-md bg-muted/40 p-2 text-xs leading-relaxed text-muted-foreground">{{ lines.join("\n") }}</pre>
      <p v-else class="text-xs text-muted-foreground">
        {{ matching ? "Ожидаем записи от задачи…" : "Журнал появится после запуска обучения этой модели." }}
      </p>
    </div>
  </Panel>
</template>
