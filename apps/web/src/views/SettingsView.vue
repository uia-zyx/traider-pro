<script setup lang="ts">
import { RouterLink } from "vue-router"
import AdminView from "@/views/AdminView.vue"
</script>

<template>
  <div class="flex w-full flex-col gap-4 pb-8 pt-1 lg:max-w-6xl">
    <div>
      <h1 class="text-lg font-semibold tracking-tight">Настройки</h1>
      <nav class="mt-2 flex flex-wrap gap-3 text-xs" aria-label="Другие настройки">
        <RouterLink to="/universe" class="text-primary hover:underline">Списки акций</RouterLink>
        <RouterLink to="/data" class="text-primary hover:underline">Свечи MOEX</RouterLink>
        <RouterLink to="/markets" class="text-primary hover:underline">Источники рыночных данных</RouterLink>
      </nav>
    </div>
    <AdminView class="!max-w-none" />
  </div>
</template>
