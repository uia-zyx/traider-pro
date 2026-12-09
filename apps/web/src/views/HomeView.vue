<script setup lang="ts">
import { computed, onMounted, ref, shallowRef } from "vue"
import { RouterLink, useRouter } from "vue-router"
import { Play } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import JobStrip from "@/components/desk/JobStrip.vue"
import EquityChart from "@/components/charts/EquityChart.vue"
import { api } from "@/lib/api"
import { money, pct, toNum, tone } from "@/lib/format"
import { useRlStore } from "@/stores/rl"
import { useModelsStore } from "@/stores/models"

const router = useRouter()
const rl = useRlStore()
const alpha = useModelsStore()
const live = shallowRef<{ connected: boolean; equity?: number; mode?: string } | null>(null)
const ready = ref(false)

const top = computed(() => rl.board.filter((r) => r.ok !== false).slice(0, 5))
const hasRl = computed(() => rl.board.length > 0)

async function loadLive() {
  try {
    const st = await api.liveStatus()
    if (!st.connected) {
      live.value = { connected: false }
      return
    }
    const p = await api.livePortfolio().catch(() => null)
    live.value = {
      connected: true,
      equity: toNum(p?.equity_rub ?? p?.equity ?? st.equity),
      mode: String(st.trading_mode || st.mode || ""),
    }
  } catch {
    live.value = null
  }
}

function open(id?: string) {
  if (id) rl.select(id)
  void router.push(id ? "/rl" : "/lab")
}

onMounted(async () => {
  await Promise.all([rl.init(), alpha.load(), loadLive()])
  ready.value = true
})
</script>

<template>
  <div class="flex w-full flex-col gap-4 pb-8 pt-1 lg:max-w-5xl">
    <div>
      <h1 class="font-display text-2xl font-semibold tracking-[0.04em]">TRAIDER</h1>
      <p class="mt-1 text-sm text-muted-foreground">
        <template v-if="hasRl">
          {{ rl.board.length }} моделей · {{ rl.settings.tickers.length }} акций
        </template>
        <template v-else>Обучение на {{ rl.settings.tickers.length || 30 }} акциях MOEX</template>
      </p>
    </div>

    <Button class="h-14 text-base" data-testid="home-open-lab" @click="router.push('/lab')">
      <Play class="h-4 w-4" />
      {{ hasRl ? 'В лабораторию · переобучить' : 'В лабораторию · обучить' }}
    </Button>
    <JobStrip />

    <div class="grid grid-cols-2 gap-4">
      <Stat
        v-if="live?.connected"
        label="Капитал"
        :value="money(live.equity)"
        :hint="live.mode === 'real' ? 'БКС реальный' : 'виртуальный'"
      />
      <Stat v-else label="Капитал" value="—" hint="не подключено" tone="muted" />
      <Stat
        label="Доходность RL"
        hint="Отложенный тест портфеля"
        :value="pct(rl.portfolio?.ret)"
        :tone="tone(rl.portfolio?.ret)"
      />
    </div>

    <Panel v-if="rl.portfolioEquity.equity.length > 1" title="Кривая капитала">
      <EquityChart :equity="rl.portfolioEquity.equity" :times="rl.portfolioEquity.time" :height="180" />
    </Panel>

    <Panel v-if="top.length || alpha.models.length" title="Лучшие модели" body-class="!p-0">
      <div v-if="top.length" class="divide-y divide-border">
        <button
          v-for="row in top"
          :key="String(row.run_id)"
          type="button"
          class="flex min-h-12 w-full items-center justify-between gap-2 px-3 py-2 text-left text-sm active:bg-muted/40"
          @click="open(row.run_id)"
        >
          <span class="min-w-0 truncate font-medium">#{{ row.rank }} {{ row.ticker }}</span>
          <span class="desk-num shrink-0 text-xs font-medium" :class="(row.ret ?? 0) >= 0 ? 'buy' : 'sell'">
            {{ pct(row.ret) }}
          </span>
        </button>
      </div>
      <div v-else class="divide-y divide-border">
        <button
          v-for="m in alpha.models.slice(0, 5)"
          :key="m.id"
          type="button"
          class="flex min-h-12 w-full items-center justify-between gap-2 px-3 py-2 text-left text-sm active:bg-muted/40"
          @click="open()"
        >
          <span class="min-w-0 truncate font-medium">{{ m.name }}</span>
        </button>
      </div>
    </Panel>

    <div v-else-if="ready" class="text-sm text-muted-foreground">
      Моделей пока нет — откройте Лабораторию.
    </div>
    <p v-if="rl.boardError" class="text-sm text-destructive">{{ rl.boardError }}</p>
  </div>
</template>
