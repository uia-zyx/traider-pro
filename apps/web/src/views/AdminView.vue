<script setup lang="ts">
import { computed, onMounted, ref, shallowRef } from "vue"
import { RefreshCw, Save } from "lucide-vue-next"
import Button from "@/components/ui/Button.vue"
import Input from "@/components/ui/Input.vue"
import Badge from "@/components/ui/Badge.vue"
import Panel from "@/components/desk/Panel.vue"
import Stat from "@/components/desk/Stat.vue"
import { api } from "@/lib/api"

const overview = shallowRef<Record<string, unknown> | null>(null)
const secrets = shallowRef<Array<{ key: string; set: boolean; masked: string | null; hint?: string }>>([])
const edits = ref<Record<string, string>>({})
const token = ref(localStorage.getItem("traider_admin_token") || "")
const error = ref("")
const message = ref("")

const bcsSecrets = computed(() =>
  secrets.value.filter((s) => s.key.startsWith("BCS_")),
)
const otherSecrets = computed(() =>
  secrets.value.filter((s) => !s.key.startsWith("BCS_")),
)

const live = computed(() => (overview.value?.live as Record<string, unknown>) || null)

async function load() {
  error.value = ""
  try {
    if (token.value) localStorage.setItem("traider_admin_token", token.value)
    else localStorage.removeItem("traider_admin_token")
    const data = await api.adminOverview(token.value || undefined)
    overview.value = (data.app as Record<string, unknown>) || data
    secrets.value = (data.secrets as typeof secrets.value) || []
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  }
}

async function save() {
  message.value = ""
  const values: Record<string, string | null> = {}
  for (const [k, v] of Object.entries(edits.value)) {
    values[k] = v.trim() ? v : null
  }
  await api.adminSaveSecrets(values, token.value || undefined)
  edits.value = {}
  message.value = "Сохранено"
  await load()
}

onMounted(load)
</script>

<template>
  <div class="mx-auto flex w-full max-w-3xl flex-col gap-2">
    <Panel title="Access">
      <template #actions>
        <Button variant="ghost" size="icon" @click="load"><RefreshCw class="h-4 w-4" /></Button>
      </template>
      <label class="block text-[10px] uppercase text-muted-foreground">
        Admin token
        <Input v-model="token" type="password" class="mt-1" placeholder="ADMIN_TOKEN если задан" />
      </label>
      <p v-if="error" class="mt-2 text-sm text-destructive">{{ error }}</p>
      <p v-if="message" class="mt-2 text-sm text-primary">{{ message }}</p>
    </Panel>

    <div v-if="live" class="grid grid-cols-2 gap-2 sm:grid-cols-4">
      <Panel body-class="!py-2.5">
        <Stat label="BCS" :value="live.connected ? 'online' : 'off'" :tone="live.connected ? 'buy' : 'muted'" />
      </Panel>
      <Panel body-class="!py-2.5">
        <Stat label="Mode" :value="String(live.trading_mode || live.mode || '—')" />
      </Panel>
      <Panel body-class="!py-2.5">
        <Stat label="Token" :value="live.token_configured ? 'set' : '—'" />
      </Panel>
      <Panel body-class="!py-2.5">
        <Stat label="WS" :value="live.ws_connected ? 'on' : 'off'" />
      </Panel>
    </div>

    <Panel title="BCS Trade API">
      <p class="mb-3 text-[11px] text-muted-foreground">
        Refresh-токен из кабинета БКС (Мир инвестиций → Токены API). Client ID: trade-api-write / trade-api-read.
      </p>
      <div class="space-y-3">
        <div v-for="s in bcsSecrets" :key="s.key" class="space-y-1">
          <div class="flex items-center gap-2">
            <p class="text-xs font-medium">{{ s.key }}</p>
            <Badge :variant="s.set ? 'success' : 'warn'">{{ s.set ? 'set' : 'empty' }}</Badge>
          </div>
          <p v-if="s.set" class="desk-num text-[10px] text-muted-foreground">{{ s.masked }}</p>
          <Input
            v-model="edits[s.key]"
            :type="s.key.includes('TOKEN') ? 'password' : 'text'"
            :placeholder="s.hint || 'новое значение'"
          />
        </div>
        <p v-if="!bcsSecrets.length" class="text-xs text-muted-foreground">Нет BCS ключей в списке секретов</p>
      </div>
    </Panel>

    <Panel v-if="otherSecrets.length" title="Прочие секреты">
      <div class="space-y-3">
        <div v-for="s in otherSecrets" :key="s.key" class="space-y-1">
          <p class="text-xs font-medium">
            {{ s.key }}
            <span class="text-muted-foreground">{{ s.set ? s.masked : 'не задан' }}</span>
          </p>
          <Input v-model="edits[s.key]" :placeholder="s.hint || 'новое значение'" />
        </div>
      </div>
    </Panel>

    <div class="flex gap-2">
      <Button @click="save"><Save class="h-3.5 w-3.5" /> Сохранить</Button>
    </div>

    <Panel v-if="overview" title="App snapshot" body-class="!p-0">
      <pre class="max-h-64 overflow-auto p-3 font-mono text-[10px] text-muted-foreground">{{ JSON.stringify(overview, null, 2) }}</pre>
    </Panel>
  </div>
</template>
