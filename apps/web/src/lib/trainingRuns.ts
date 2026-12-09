import type { Job } from "@/lib/api"

export const TRAINING_RUN_NAME_LIMIT = 80
const moscowDate = new Intl.DateTimeFormat("ru-RU", {
  year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
  timeZone: "Europe/Moscow", hourCycle: "h23",
})

export function trainingRunNameError(value: string) {
  return Array.from(value.trim()).length > TRAINING_RUN_NAME_LIMIT ? `Имя прогона должно быть не длиннее ${TRAINING_RUN_NAME_LIMIT} символов.` : ""
}

export function trainingRunName(job: Job, fallback: string) {
  return (typeof job.config?.name === "string" && job.config.name.trim()) || fallback
}

function formatTime(value?: string | null) {
  if (!value) return ""
  const time = Date.parse(value)
  return Number.isFinite(time) ? `${moscowDate.format(time)} МСК` : ""
}

export function trainingRunTime(job: Job) {
  const finished = formatTime(job.finished_at)
  if (finished) return `Завершён ${finished}`
  const created = formatTime(job.created_at)
  return created ? `Создан ${created}` : ""
}
