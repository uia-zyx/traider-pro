<script setup lang="ts">
import { computed, onMounted, ref } from "vue"
import { RouterLink, useRouter } from "vue-router"
import { ArrowRight, Check } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import Panel from "@/components/desk/Panel.vue"
import TickerPicker from "@/components/TickerPicker.vue"
import { api } from "@/lib/api"

const router = useRouter()
const category = ref<"watch" | "trade">("trade")
const busy = ref(true)
const error = ref("")
const message = ref("")
const watch = ref<string[]>([])
const trade = ref<string[]>([])
const virtualCash = ref(1_000_000)
const leverage = ref(1)
const snapshot = ref("")
const current = computed({
  get: () => category.value === "watch" ? watch.value : trade.value,
  set: (value: string[]) => {
    if (category.value === "watch") watch.value = value
    else trade.value = value
  },
})
const settings = computed(() => ({
  watch_tickers: watch.value, trade_tickers: trade.value,
  virtual_cash: virtualCash.value, default_leverage: leverage.value,
}))
const dirty = computed(() => snapshot.value !== JSON.stringify(settings.value))

function load(prefs: Partial<Awaited<ReturnType<typeof api.platformPrefs>>>) {
  watch.value = prefs.watch_tickers ?? []
  trade.value = prefs.trade_tickers ?? []
  virtualCash.value = prefs.virtual_cash ?? 1_000_000
  leverage.value = prefs.default_leverage ?? 1
  snapshot.value = JSON.stringify(settings.value)
}

onMounted(async () => {
  try {
    load(await api.platformPrefs())
  } catch (failure) {
    error.value = (failure as Error).message
  } finally {
    busy.value = false
  }
})

async function save() {
  error.value = ""
  message.value = ""
  if (!Number.isFinite(virtualCash.value) || virtualCash.value <= 0 || !Number.isFinite(leverage.value) || leverage.value < 1 || leverage.value > 20) {
    error.value = "Укажите положительный капитал и плечо от 1× до 20×"
    return false
  }
  busy.value = true
  try {
    const saved = await api.savePlatformPrefs(settings.value)
    load(saved as Awaited<ReturnType<typeof api.platformPrefs>>)
    window.dispatchEvent(new CustomEvent("traider-prefs-updated"))
    message.value = "Списки сохранены"
    return true
  } catch (failure) {
    error.value = (failure as Error).message
    return false
  } finally {
    busy.value = false
  }
}

async function startResearch() {
  if (dirty.value && !await save()) return
  await router.push({ name: "lab", query: { universe: "saved" } })
}
</script>

<template>
  <div class="mx-auto w-full max-w-[1080px] space-y-4 pb-8" data-testid="universe-view">
    <header class="flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 class="text-xl font-semibold tracking-tight">Списки акций</h1>
        <p class="mt-1 text-sm text-muted-foreground">Наблюдение в терминале и список для стратегий.</p>
      </div>
      <RouterLink to="/trade" class="text-sm font-medium text-primary hover:underline">Открыть терминал</RouterLink>
    </header>

    <Panel title="Тикеры MOEX">
      <div class="mb-4 grid grid-cols-2 gap-1 rounded-lg border border-border p-1" role="group" aria-label="Список акций">
        <Button
          v-for="item in ([{ id: 'trade', text: 'Стратегии', count: trade.length }, { id: 'watch', text: 'Терминал', count: watch.length }] as const)"
          :key="item.id" type="button" :variant="category === item.id ? 'secondary' : 'ghost'"
          :aria-pressed="category === item.id" @click="category = item.id"
        >{{ item.text }} · {{ item.count }}</Button>
      </div>
      <TickerPicker
        v-if="!busy || snapshot"
        v-model="current" :auto-defaults="false" :auto-fetch="false" :enable-fetch="false"
        :label="category === 'trade' ? 'Акции для расчёта стратегий' : 'Акции для наблюдения'"
      />
      <p v-else class="text-sm text-muted-foreground" role="status">Загружаем списки…</p>
    </Panel>

    <Panel>
      <details>
        <summary class="cursor-pointer text-sm font-medium">Параметры счёта по умолчанию</summary>
        <div class="mt-3 grid gap-3 sm:grid-cols-2">
          <label class="space-y-1.5 text-sm text-muted-foreground">
            <span>Капитал виртуального счёта, ₽</span>
            <Input v-model.number="virtualCash" type="number" min="1" />
          </label>
          <label class="space-y-1.5 text-sm text-muted-foreground">
            <span>Плечо для стратегий</span>
            <Input v-model.number="leverage" type="number" min="1" max="20" step="1" />
          </label>
        </div>
      </details>
    </Panel>

    <div class="flex flex-wrap items-center gap-2.5">
      <Button :disabled="busy || !dirty" data-testid="universe-save" @click="save">
        <Check class="size-4" aria-hidden="true" /> Сохранить
      </Button>
      <Button variant="outline" :disabled="busy || trade.length < 2" data-testid="universe-train" @click="startResearch">
        Использовать в Лаборатории <ArrowRight class="size-4" aria-hidden="true" />
      </Button>
      <p v-if="error" class="text-sm text-destructive" role="alert">{{ error }}</p>
      <p v-else-if="message && !dirty" class="text-sm text-muted-foreground" role="status">{{ message }}</p>
    </div>
  </div>
</template>
