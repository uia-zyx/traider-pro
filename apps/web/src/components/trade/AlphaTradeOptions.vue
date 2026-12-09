<script setup lang="ts">
const allocation = defineModel<"topk" | "z_sigma" | "finrlx">("allocation", { required: true })
const topk = defineModel<number>("topk", { required: true })
const rebalance = defineModel<number>("rebalance", { required: true })
const meta = defineModel<boolean>("meta", { required: true })
const leverage = defineModel<"auto" | number>("leverage", { required: true })

defineProps<{ disabled: boolean }>()
</script>

<template>
  <details class="rounded-lg border border-border px-3 py-2" data-testid="trade-alpha-options">
    <summary class="cursor-pointer text-sm font-medium">Настройки Alpha</summary>
    <fieldset :disabled="disabled" class="mt-3 grid gap-3 sm:grid-cols-2">
      <label class="grid gap-1 text-xs">
        Метод аллокации
        <select v-model="allocation" class="h-9 rounded border border-border bg-background px-2 text-sm">
          <option value="z_sigma">По силе сигнала</option>
          <option value="topk">Топ акций</option>
          <option value="finrlx">FinRL-X</option>
        </select>
      </label>
      <label v-if="allocation !== 'z_sigma'" class="grid gap-1 text-xs">
        Бумаг на сторону
        <input v-model.number="topk" type="number" min="1" max="15" class="h-9 rounded border border-border bg-background px-2 text-sm" />
      </label>
      <label class="grid gap-1 text-xs">
        Ребалансировка, баров
        <input v-model.number="rebalance" type="number" min="1" max="200" class="h-9 rounded border border-border bg-background px-2 text-sm" />
      </label>
      <label class="grid gap-1 text-xs">
        Плечо
        <select v-model="leverage" class="h-9 rounded border border-border bg-background px-2 text-sm">
          <option value="auto">Авто</option>
          <option v-for="value in [1, 2, 3, 5, 10, 15, 20, 25]" :key="value" :value="value">×{{ value }}</option>
        </select>
      </label>
      <label class="flex items-center gap-2 text-sm">
        <input v-model="meta" type="checkbox" class="accent-primary" />
        Коррекция размера позиции по метамодели
      </label>
    </fieldset>
  </details>
</template>
