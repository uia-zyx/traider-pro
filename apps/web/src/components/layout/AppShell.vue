<script setup lang="ts">
import { computed, onMounted, onBeforeUnmount, ref } from "vue"
import { RouterLink, RouterView, useRoute } from "vue-router"
import { FlaskConical, Home, LineChart, Moon, Settings, Sun } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Badge from "@/components/ui/Badge.vue"
import { useThemeStore } from "@/stores/theme"
import { useJobsStore } from "@/stores/jobs"
import { api } from "@/lib/api"

const theme = useThemeStore()
const jobs = useJobsStore()
const route = useRoute()
const apiOk = ref<boolean | null>(null)
const bcs = ref<{ connected: boolean; mode?: string; ws?: boolean } | null>(null)
let pingTimer: number | undefined

const links = [
  { to: "/", label: "Стол", icon: Home },
  { to: "/trade", label: "Торговля", icon: LineChart },
  { to: "/lab", label: "Лаборатория", icon: FlaskConical },
  { to: "/settings", label: "Настройки", icon: Settings },
]

const runningLabel = computed(() => {
  const j = jobs.running
  if (!j) return null
  const map: Record<string, string> = {
    train_alpha: "Обучение",
    train_alpha_rank: "Обучение",
    train_rl: "Обучение RL",
    train_note_torch: "Обучение модели",
    backtest_alpha: "Бэктест",
    backtest_rl: "Бэктест RL",
    screen_universe: "Скрининг",
    screen_speculate: "Скрининг",
  }
  const label = map[String(j.type)] || String(j.type)
  return `${label} · ${j.status}`
})

async function ping() {
  try {
    const r = await fetch("/api/health", { cache: "no-store" })
    apiOk.value = r.ok
  } catch {
    apiOk.value = false
  }
  try {
    const st = await api.liveStatus()
    bcs.value = {
      connected: Boolean(st.connected),
      mode: String(st.trading_mode || st.mode || ""),
      ws: Boolean(st.ws_connected),
    }
  } catch {
    bcs.value = null
  }
}

onMounted(() => {
  void jobs.resume().catch(() => undefined)
  void ping()
  pingTimer = window.setInterval(() => void ping(), 8_000)
})

onBeforeUnmount(() => {
  if (pingTimer) window.clearInterval(pingTimer)
})

function isActive(path: string) {
  return path === "/" ? route.path === "/" : route.path.startsWith(path)
}

function navClass(path: string) {
  return [
    "group flex items-center gap-2.5 rounded-md px-2.5 py-2 text-[13px] font-medium transition-colors",
    isActive(path)
      ? "bg-primary/15 text-primary"
      : "text-muted-foreground hover:bg-muted/50 hover:text-foreground",
  ]
}

function tabClass(path: string) {
  return [
    "flex min-h-14 flex-1 flex-col items-center justify-center gap-0.5 text-[11px] font-medium transition-colors",
    isActive(path) ? "text-primary" : "text-muted-foreground",
  ]
}
</script>

<template>
  <div class="flex h-full min-h-0 flex-col lg:grid lg:grid-cols-[180px_minmax(0,1fr)]">
    <aside class="desk-rail hidden min-h-0 p-3 lg:flex lg:h-full lg:flex-col lg:gap-4">
      <div class="px-1 pt-1">
        <p class="font-display text-lg font-semibold tracking-[0.04em] text-foreground">TRAIDER</p>
        <p class="text-[11px] uppercase tracking-[0.22em] text-primary/80">desk · moex</p>
      </div>
      <nav class="flex flex-1 flex-col gap-0.5">
        <RouterLink v-for="l in links" :key="l.to" :to="l.to" :class="navClass(l.to)">
          <component :is="l.icon" class="h-4 w-4 shrink-0 opacity-80" />
          {{ l.label }}
        </RouterLink>
      </nav>
    </aside>

    <div class="flex h-full min-h-0 min-w-0 flex-col">
      <header class="desk-header z-20 flex shrink-0 items-center gap-2 px-3 py-1.5">
        <div class="min-w-0 flex-1">
          <p class="truncate text-[13px] font-medium tracking-tight">{{ route.meta.title }}</p>
          <p v-if="route.meta.subtitle" class="truncate text-[11px] text-muted-foreground">
            {{ route.meta.subtitle }}
          </p>
        </div>
        <div class="flex items-center gap-1.5">
          <Badge :variant="apiOk === false ? 'destructive' : apiOk ? 'success' : 'secondary'">
            {{ apiOk === false ? "Нет связи" : apiOk ? "API" : "…" }}
          </Badge>
          <Badge
            :variant="bcs?.connected ? 'success' : 'outline'"
            class="hidden normal-case tracking-normal sm:inline-flex"
          >
            <span
              class="mr-1 inline-block h-1.5 w-1.5 rounded-full"
              :class="bcs?.connected ? 'animate-pulse-dot bg-success' : 'bg-muted-foreground'"
            />
            БКС
            {{
              bcs?.connected
                ? bcs.mode === "real"
                  ? "реальный"
                  : bcs.mode === "virtual"
                    ? "вирт."
                    : "вкл"
                : "выкл"
            }}
          </Badge>
          <Badge
            v-if="runningLabel"
            variant="warn"
            class="hidden normal-case tracking-normal sm:inline-flex"
          >
            {{ runningLabel }}
          </Badge>
        </div>
        <Button
          variant="ghost"
          size="icon"
          :title="theme.isLight ? 'Тёмная тема' : 'Светлая тема'"
          @click="theme.toggle()"
        >
          <Moon v-if="theme.isLight" class="h-4 w-4" />
          <Sun v-else class="h-4 w-4" />
        </Button>
      </header>

      <main class="min-h-0 flex-1 overflow-auto px-3 py-3 md:px-5 md:py-4 xl:px-6">
        <RouterView v-slot="{ Component }">
          <component :is="Component" class="min-h-0 w-full max-w-none" />
        </RouterView>
      </main>

      <nav
        class="desk-header flex shrink-0 border-t border-border pb-[env(safe-area-inset-bottom)] lg:hidden"
        aria-label="Основная навигация"
      >
        <RouterLink v-for="l in links" :key="l.to" :to="l.to" :class="tabClass(l.to)">
          <component :is="l.icon" class="h-5 w-5" />
          {{ l.label }}
        </RouterLink>
      </nav>
    </div>
  </div>
</template>
