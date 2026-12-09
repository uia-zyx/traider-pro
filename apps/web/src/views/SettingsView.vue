<script setup lang="ts">
import { defineAsyncComponent, ref } from "vue"
import { RouterLink } from "vue-router"
import { ChevronDown } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import AdminView from "@/views/AdminView.vue"

const DataAdv = defineAsyncComponent(() => import("@/views/DataView.vue"))
const showData = ref(false)
</script>

<template>
  <div class="flex w-full flex-col gap-4 pb-8 pt-1 lg:max-w-6xl">
    <div>
      <h1 class="text-lg font-semibold tracking-tight">Настройки</h1>
      <p class="text-xs text-muted-foreground">
        Секреты БКС и данные рынка. Списки акций —
        <RouterLink to="/universe" class="text-primary hover:underline">вкладка «Акции»</RouterLink>.
      </p>
    </div>

    <AdminView class="!max-w-none" />

    <div class="border-t border-border pt-3">
      <Button variant="ghost" class="w-full justify-between" @click="showData = !showData">
        Данные · тикеры и свечи
        <ChevronDown class="h-3.5 w-3.5 transition" :class="showData ? 'rotate-180' : ''" />
      </Button>
      <div v-if="showData" class="mt-2 min-h-[560px]">
        <DataAdv />
      </div>
    </div>
  </div>
</template>
