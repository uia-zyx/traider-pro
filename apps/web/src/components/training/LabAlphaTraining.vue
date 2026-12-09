<script setup lang="ts">
import { LineChart, Play } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"

defineProps<{
  holdoutMonths: number
  lookbackDays: number
  horizon: number
  disabled: boolean
  preparing: boolean
}>()
defineEmits<{ train: []; validate: [] }>()
</script>

<template>
  <div class="space-y-2">
    <p class="text-xs text-muted-foreground">
      {{ holdoutMonths }} мес. теста · {{ lookbackDays }} дней истории · горизонт {{ horizon }} баров
    </p>
    <div class="flex flex-wrap gap-2">
      <Button type="button" size="sm" :disabled="disabled" data-testid="start-train" @click="$emit('train')">
        <Play class="h-3.5 w-3.5" /> {{ preparing ? "Готовим данные…" : "Обучить и проверить" }}
      </Button>
      <Button type="button" variant="outline" size="sm" :disabled="disabled" data-testid="start-wf" @click="$emit('validate')">
        <LineChart class="h-3.5 w-3.5" /> Только walk-forward
      </Button>
    </div>
  </div>
</template>
