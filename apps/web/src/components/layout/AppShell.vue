<script setup lang="ts">
import { computed, nextTick, onMounted, onBeforeUnmount, ref } from "vue"
import { RouterLink, RouterView, useRoute } from "vue-router"
import { Activity, Bot, ChartNoAxesCombined, CandlestickChart, FlaskConical, Globe, Home, Layers, LineChart, List, Menu, Moon, Settings, Sun, X } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Badge from "@/components/ui/Badge.vue"
import { useThemeStore } from "@/stores/theme"
import { useJobsStore } from "@/stores/jobs"
import { api } from "@/lib/api"
import { jobStatusLabel, jobTypeLabel } from "@/lib/jobPresentation"

const theme = useThemeStore()
const jobs = useJobsStore()
const route = useRoute()
const apiOk = ref<boolean | null>(null)
const account = ref<Record<string, unknown> | null>(null)
let pinging = false
let pingTimer: number | undefined
const menuOpen = ref(false)

const home = { to: "/", label: "Обзор", icon: Home }
const groups = [
  {
    label: "Торговля",
    links: [
      { to: "/trade", label: "Терминал", icon: LineChart },
      { to: "/trade?mode=auto", label: "Автоторговля", icon: Bot },
      { to: "/universe", label: "Списки акций", icon: List },
    ],
  },
  {
    label: "Исследования",
    links: [
      { to: "/lab", label: "Лаборатория", icon: FlaskConical },
      { to: "/training/algorithms", label: "Алгоритмы обучения", icon: Layers },
      { to: "/compare", label: "Сравнение стратегий", icon: ChartNoAxesCombined },
      { to: "/models", label: "Модели", icon: Layers },
      { to: "/sim", label: "Симуляции", icon: Activity },
    ],
  },
  {
    label: "Данные и настройки",
    links: [
      { to: "/markets", label: "Рынки", icon: Globe },
      { to: "/data", label: "Свечи MOEX", icon: CandlestickChart },
      { to: "/settings", label: "Настройки", icon: Settings },
    ],
  },
] as const
const quickLinks = [home, groups[0]!.links[0], groups[1]!.links[0], groups[2]!.links[0]]

const runningLabel = computed(() => {
  const job = jobs.running
  return job ? `${jobTypeLabel[job.type] ?? job.type} · ${jobStatusLabel[job.status]}` : null
})

const accountLabel = computed(() => {
  const state = account.value
  if (!state?.connected) return "Счёт отключён"
  const mode = state.trading_mode ?? state.mode
  if (mode === "virtual" || mode === "paper") return "Виртуальный счёт"
  if (mode === "real" || mode === "bcs") return "Счёт БКС"
  return "Режим без брокера"
})

async function ping() {
  if (pinging) return
  pinging = true
  const [health, status] = await Promise.allSettled([api.health(), api.liveStatus()])
  apiOk.value = health.status === "fulfilled" && health.value.ok
  account.value = status.status === "fulfilled" ? status.value : null
  pinging = false
}

async function toggleMenu() {
  if (menuOpen.value) {
    closeMenu(true)
    return
  }
  menuOpen.value = true
  await nextTick()
  document.querySelector<HTMLElement>("#app-menu a")?.focus()
}

function closeMenu(restoreFocus = false) {
  if (!menuOpen.value) return
  menuOpen.value = false
  if (restoreFocus) document.getElementById("app-menu-toggle")?.focus()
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
  if (path === "/lab") return route.name === "lab"
  if (path === "/trade?mode=auto") return route.name === "trade" && route.query.mode === "auto"
  if (path === "/trade") return route.name === "trade" && route.query.mode !== "auto"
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
  <div class="relative flex h-full min-h-0 flex-col lg:grid lg:grid-cols-[188px_minmax(0,1fr)]" @keydown.esc="closeMenu(true)">
    <aside
      id="app-menu"
      class="desk-rail overflow-auto p-3 lg:static lg:flex lg:h-full lg:flex-col lg:gap-4"
      :class="menuOpen ? 'absolute inset-x-0 bottom-[calc(3.5rem+env(safe-area-inset-bottom))] top-14 z-30 bg-background shadow-xl' : 'hidden'"
    >
      <div class="hidden px-1 pt-1 lg:block">
        <p class="font-display text-lg font-semibold tracking-[0.04em] text-foreground">TRAIDER</p>
      </div>
      <nav class="space-y-4" aria-label="Все разделы">
        <RouterLink :to="home.to" :class="navClass(home.to)" :aria-current="isActive(home.to) ? 'page' : undefined" @click="closeMenu()">
          <Home class="h-4 w-4" /> {{ home.label }}
        </RouterLink>
        <div v-for="(group, i) in groups" :key="group.label" :aria-labelledby="`nav-group-${i}`" role="group">
          <p :id="`nav-group-${i}`" class="mb-1 px-2.5 text-[10px] font-semibold uppercase tracking-wide text-muted-foreground">
            {{ group.label }}
          </p>
          <RouterLink v-for="link in group.links" :key="link.to" :to="link.to" :class="navClass(link.to)" :aria-current="isActive(link.to) ? 'page' : undefined" @click="closeMenu()">
            <component :is="link.icon" class="h-4 w-4 shrink-0 opacity-80" />
            {{ link.label }}
          </RouterLink>
        </div>
      </nav>
    </aside>

    <div class="flex h-full min-h-0 min-w-0 flex-col">
      <header class="desk-header z-20 flex min-h-14 shrink-0 items-center gap-2 px-3 py-1.5">
        <Button id="app-menu-toggle" variant="ghost" size="icon" class="lg:hidden" aria-controls="app-menu" :aria-expanded="menuOpen" :aria-label="menuOpen ? 'Закрыть меню' : 'Открыть меню'" @click="toggleMenu">
          <X v-if="menuOpen" class="h-5 w-5" />
          <Menu v-else class="h-5 w-5" />
        </Button>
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
            :variant="account?.connected ? 'success' : 'outline'"
            class="hidden normal-case tracking-normal sm:inline-flex"
          >
            {{ accountLabel }}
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
          :aria-label="theme.isLight ? 'Включить тёмную тему' : 'Включить светлую тему'"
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
        <RouterLink v-for="l in quickLinks" :key="l.to" :to="l.to" :class="tabClass(l.to)" :aria-current="isActive(l.to) ? 'page' : undefined" @click="closeMenu()">
          <component :is="l.icon" class="h-5 w-5" />
          {{ l.label }}
        </RouterLink>
      </nav>
    </div>
  </div>
</template>
