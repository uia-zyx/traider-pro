<script setup lang="ts">
import { onMounted } from "vue"
import AppShell from "@/components/layout/AppShell.vue"
import { useThemeStore } from "@/stores/theme"

const theme = useThemeStore()
onMounted(() => {
  theme.set(theme.mode)
})
</script>

<template>
  <AppShell />
</template>
