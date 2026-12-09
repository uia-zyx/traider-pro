import { type ClassValue, clsx } from "clsx"
import { twMerge } from "tailwind-merge"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function formatPct(v: number | null | undefined, digits = 1): string {
  if (v == null || Number.isNaN(v)) return "—"
  return `${(v * 100).toFixed(digits)}%`
}

export function formatNum(v: number | null | undefined, digits = 0): string {
  if (v == null || Number.isNaN(v)) return "—"
  return v.toLocaleString("ru-RU", {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  })
}

export function jobStatusRu(status: string | null | undefined): string {
  switch (status) {
    case "queued":
      return "в очереди"
    case "running":
      return "выполняется"
    case "completed":
      return "завершено"
    case "failed":
      return "ошибка"
    case "stopped":
      return "остановлено"
    case "idle":
      return "ожидание"
    default:
      return status || "—"
  }
}

export function jobTypeRu(type: string | null | undefined): string {
  if (type === "train") return "обучение"
  if (type === "sim") return "симуляция"
  return type || "—"
}

export function modelKindRu(kind: string): string {
  if (kind === "best") return "лучший"
  if (kind === "final") return "финал"
  if (kind === "checkpoint") return "чекпоинт"
  return kind
}

/** MOEX ISS intervals → подписи для UI */
export const TIMEFRAMES = [
  { interval: 1, label: "1 минута" },
  { interval: 10, label: "10 минут" },
  { interval: 30, label: "30 минут" },
  { interval: 60, label: "1 час" },
  { interval: 4, label: "4 часа" },
  { interval: 24, label: "1 день" },
  { interval: 7, label: "1 неделя" },
  { interval: 31, label: "1 месяц" },
] as const

export function timeframeLabel(interval: number | null | undefined): string {
  if (interval == null) return "—"
  const hit = TIMEFRAMES.find((t) => t.interval === interval)
  return hit?.label ?? String(interval)
}
