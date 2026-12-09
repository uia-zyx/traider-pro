import { computed, ref, watchEffect } from "vue"
import { defineStore } from "pinia"

/** Internal ids: dark | light. Legacy localStorage value "blue" = light. */
export type ThemeMode = "light" | "dark"

const KEY = "traider-theme"

function normalize(raw: string | null): ThemeMode {
  if (raw === "light" || raw === "blue") return "light"
  if (raw === "dark") return "dark"
  return "dark"
}

function applyDom(mode: ThemeMode) {
  const root = document.documentElement
  root.dataset.theme = mode
  root.classList.toggle("dark", mode === "dark")
  root.classList.toggle("light", mode === "light")
  root.style.colorScheme = mode === "dark" ? "dark" : "light"
}

export const useThemeStore = defineStore("theme", () => {
  const mode = ref<ThemeMode>(normalize(localStorage.getItem(KEY)))
  const isDark = computed(() => mode.value === "dark")
  const isLight = computed(() => mode.value === "light")

  // apply immediately on store init (before mount)
  applyDom(mode.value)
  localStorage.setItem(KEY, mode.value)

  watchEffect(() => {
    applyDom(mode.value)
    localStorage.setItem(KEY, mode.value)
  })

  function toggle() {
    mode.value = mode.value === "dark" ? "light" : "dark"
  }

  function set(next: ThemeMode | "blue") {
    mode.value = normalize(next)
  }

  return { mode, isDark, isLight, toggle, set }
})
