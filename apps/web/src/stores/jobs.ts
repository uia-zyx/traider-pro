import { computed, ref, shallowRef } from "vue"
import { defineStore } from "pinia"
import { api, subscribeJobEvents, type Job, type JobType } from "@/lib/api"

export const useJobsStore = defineStore("jobs", () => {
  const jobs = shallowRef<Job[]>([])
  const activeId = ref<string | null>(null)
  const logLines = shallowRef<string[]>([])
  const error = ref<string | null>(null)
  const lastResult = shallowRef<Record<string, unknown> | null>(null)
  let unsub: (() => void) | null = null

  const active = computed(() => jobs.value.find((j) => j.id === activeId.value) ?? null)
  const running = computed(
    () => jobs.value.find((j) => j.status === "queued" || j.status === "running") ?? null,
  )

  async function refresh() {
    jobs.value = await api.listJobs()
  }

  function attach(id: string, opts?: { force?: boolean }) {
    // Already streaming this job — keep buffer (page navigation / double init).
    if (!opts?.force && activeId.value === id && unsub) return
    unsub?.()
    activeId.value = id
    logLines.value = []
    lastResult.value = null
    unsub = subscribeJobEvents(id, {
      onLog: (line) => {
        logLines.value = [...logLines.value.slice(-800), line]
      },
      onStatus: (job) => {
        jobs.value = [job, ...jobs.value.filter((j) => j.id !== job.id)]
      },
      onDone: async (job) => {
        jobs.value = [job, ...jobs.value.filter((j) => j.id !== job.id)]
        if (job.status === "completed") {
          try {
            lastResult.value = await api.jobResult(job.id)
          } catch {
            lastResult.value = null
          }
        }
      },
      onError: () => {
        void refresh()
      },
    })
  }

  /** After page reload: find queued/running job and re-attach SSE (replays job.log). */
  async function resume(): Promise<Job | null> {
    error.value = null
    try {
      await refresh()
    } catch (e) {
      error.value = e instanceof Error ? e.message : String(e)
      return null
    }
    const run =
      jobs.value.find((j) => j.status === "queued" || j.status === "running") || null
    if (run) {
      attach(run.id)
      return run
    }
    return null
  }

  function setError(msg: string | null) {
    error.value = msg
  }

  async function start(type: JobType, config: Record<string, unknown>) {
    error.value = null
    try {
      const job = await api.createJob(type, config)
      jobs.value = [job, ...jobs.value]
      attach(job.id, { force: true })
      return job
    } catch (e) {
      error.value = e instanceof Error ? e.message : String(e)
      throw e
    }
  }

  async function stop(id: string) {
    const job = await api.stopJob(id)
    jobs.value = [job, ...jobs.value.filter((j) => j.id !== job.id)]
    return job
  }

  function clearLogs() {
    logLines.value = []
    lastResult.value = null
  }

  return {
    jobs,
    activeId,
    active,
    running,
    logLines,
    lastResult,
    error,
    refresh,
    attach,
    resume,
    start,
    stop,
    clearLogs,
    setError,
  }
})
