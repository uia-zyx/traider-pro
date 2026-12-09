import type { ModelCatalogEntry } from "@/lib/api"

const moscowDate = new Intl.DateTimeFormat("ru-RU", {
  year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
  timeZone: "Europe/Moscow", hourCycle: "h23",
})

export const modelStatusLabel = {
  validated: "Проверена",
  research_candidate: "Исследовательская",
  rejected: "Отклонена",
  archived: "Архив",
} as const

export const modelStatusTone = {
  validated: "success",
  research_candidate: "outline",
  rejected: "warn",
  archived: "outline",
} as const

export const modelAlgorithmLabel: Record<ModelCatalogEntry["kind"], string> = {
  alpha: "Alpha",
  portfolio_rl: "Портфельный RL",
  note_torch: "NoteTorch",
  cross_sectional: "Кросс-секционная модель",
  rl: "RL по одной акции",
}

export function formatModelFinished(value?: string | null) {
  const time = value ? Date.parse(value) : NaN
  return Number.isFinite(time) ? `${moscowDate.format(time)} МСК` : ""
}

export function modelReportLocation(model: ModelCatalogEntry) {
  return {
    path: "/lab",
    query: {
      algo: model.kind === "note_torch" ? "note_torch" : "portfolio_rl",
      step: "4",
      run: model.job_id,
    },
  }
}
