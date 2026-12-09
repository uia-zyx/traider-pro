<script setup lang="ts">
import Input from "@/components/ui/Input.vue"

const dateFrom = defineModel<string>("from", { default: "" })
const dateTo = defineModel<string>("to", { default: "" })

defineProps<{
  hint?: string
}>()
</script>

<template>
  <div class="space-y-1.5">
    <div class="flex items-center justify-between gap-2">
      <span class="text-sm text-muted-foreground">Период</span>
      <button
        v-if="dateFrom || dateTo"
        type="button"
        class="text-[11px] text-muted-foreground hover:text-foreground"
        @click="dateFrom = ''; dateTo = ''"
      >
        Сбросить
      </button>
    </div>
    <div class="grid grid-cols-2 gap-2">
      <label class="block space-y-1 text-sm">
        <span class="text-xs text-muted-foreground">С</span>
        <Input v-model="dateFrom" type="date" class="glass-inset rounded-xl border-white/10" />
      </label>
      <label class="block space-y-1 text-sm">
        <span class="text-xs text-muted-foreground">По</span>
        <Input v-model="dateTo" type="date" class="glass-inset rounded-xl border-white/10" />
      </label>
    </div>
    <p class="text-[11px] text-muted-foreground">
      {{ hint || "Пусто — весь доступный lookback. Любые даты из данных." }}
    </p>
  </div>
</template>
