<script setup lang="ts">
import { Play } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"

defineProps<{ holdoutMonths: number; disabled: boolean; preparing: boolean }>()
defineEmits<{ train: [] }>()
</script>

<template>
  <div class="space-y-2">
    <p class="text-xs text-muted-foreground">{{ holdoutMonths }} мес. отложенного теста</p>
    <Button type="button" size="sm" :disabled="disabled" data-testid="start-train" @click="$emit('train')">
      <Play class="h-3.5 w-3.5" /> {{ preparing ? "Готовим данные…" : "Обучить NoteTorch" }}
    </Button>
  </div>
</template>
