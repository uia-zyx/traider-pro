<script setup lang="ts">
defineProps<{
  open: boolean
  title: string
  detail?: string
  confirmLabel?: string
  danger?: boolean
}>()

const emit = defineEmits<{ confirm: []; cancel: [] }>()
</script>

<template>
  <div
    v-if="open"
    class="fixed inset-x-0 bottom-0 z-50 border-t border-border bg-card/95 px-4 py-3 backdrop-blur md:px-6"
  >
    <div class="mx-auto flex max-w-3xl flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
      <div>
        <p class="text-sm font-semibold">{{ title }}</p>
        <p v-if="detail" class="text-xs text-muted-foreground">{{ detail }}</p>
      </div>
      <div class="flex gap-2">
        <button
          type="button"
          class="h-9 rounded-md border border-border px-3 text-sm hover:bg-muted/50"
          @click="emit('cancel')"
        >
          Отмена
        </button>
        <button
          type="button"
          class="h-9 rounded-md px-3 text-sm font-medium text-white"
          :class="danger ? 'bg-destructive hover:bg-destructive/90' : 'bg-primary text-primary-foreground hover:bg-primary/90'"
          @click="emit('confirm')"
        >
          {{ confirmLabel || 'Подтвердить' }}
        </button>
      </div>
    </div>
  </div>
</template>
