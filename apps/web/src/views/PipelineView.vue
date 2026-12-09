<script setup lang="ts">
import { onMounted } from "vue"
import { useRouter } from "vue-router"

/** Legacy route — pipeline lives inside Lab (screening → train → simulation). */
const router = useRouter()
onMounted(() => {
  void router.replace("/lab")
})
</script>

<template>
  <p class="p-6 text-sm text-muted-foreground">Перенаправление в Лабораторию…</p>
</template>
