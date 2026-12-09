<script setup lang="ts">
import type { RlRow } from "@/lib/api"
import { num, pct, tone } from "@/lib/format"

const props = defineProps<{ rows: RlRow[]; selected: string }>()
const emit = defineEmits<{ select: [id: string] }>()
</script>

<template>
  <div class="max-h-[34rem] overflow-auto" data-testid="rl-leaderboard">
    <table class="w-full text-left text-xs">
      <thead class="sticky top-0 z-10 bg-background text-muted-foreground">
        <tr class="border-b border-border">
          <th scope="col" class="px-3 py-2">Агент</th>
          <th scope="col" class="px-3 py-2 text-right">Sharpe<br />Валидация</th>
          <th scope="col" class="px-3 py-2 text-right">Устойчивость<br />Валидация</th>
          <th scope="col" class="px-3 py-2 text-right">Sharpe<br />Тест</th>
          <th scope="col" class="px-3 py-2 text-right">Доходность<br />Тест</th>
          <th scope="col" class="px-3 py-2 text-right">Макс. просадка<br />Тест</th>
        </tr>
      </thead>
      <tbody class="divide-y divide-border">
        <tr v-for="row in props.rows" :key="row.run_id" :class="props.selected === row.run_id ? 'bg-primary/10' : ''">
          <th scope="row" class="px-3 py-1 font-normal">
            <button
              type="button"
              class="min-h-10 rounded text-left hover:text-primary focus-visible:ring-2 focus-visible:ring-ring"
              :aria-pressed="props.selected === row.run_id"
              @click="emit('select', row.run_id)"
            >
              <span class="font-medium">{{ row.rank ? `${row.rank}. ` : "" }}{{ row.ticker || "—" }} · {{ row.agent || row.algo || "—" }}</span>
              <span v-if="row.error" class="block text-destructive">Ошибка прогона</span>
              <span v-else-if="row.selected" class="block text-primary">В портфеле</span>
            </button>
          </th>
          <td class="desk-num px-3 py-2 text-right" :class="tone(row.val_sharpe)">{{ num(row.val_sharpe) }}</td>
          <td class="desk-num px-3 py-2 text-right">{{ num(row.val_stability_sharpe) }}</td>
          <td class="desk-num px-3 py-2 text-right" :class="tone(row.sharpe)">{{ num(row.sharpe) }}</td>
          <td class="desk-num px-3 py-2 text-right" :class="tone(row.ret)">{{ pct(row.ret) }}</td>
          <td class="desk-num px-3 py-2 text-right">{{ pct(row.max_dd) }}</td>
        </tr>
      </tbody>
    </table>
  </div>
</template>
