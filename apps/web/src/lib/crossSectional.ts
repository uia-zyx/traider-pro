import type { Job } from "@/lib/api"
import type { TrailingYear } from "@/lib/labQuality"

export const CROSS_SECTIONAL_ALGORITHM = "train_cross_sectional"
export const CROSS_SECTIONAL_MIN_TICKERS = 15
export const CROSS_SECTIONAL_MAX_TICKERS = 30

// Keep aligned with configs/research/cross-sectional-moex-2026.json.
export const CROSS_SECTIONAL_MOEX_TICKERS = [
  "SBER", "GAZP", "LKOH", "SIBN", "MGNT", "ROSN", "NVTK", "SBERP",
  "CHMF", "ALRS", "TATN", "NLMK", "SNGSP", "IRAO", "PHOR", "GTRK",
  "SNGS", "MTSS", "KROT", "MAGN", "MOEX", "RUAL",
] as const

const symbolPattern = /^[A-Z0-9][A-Z0-9_.-]{0,31}$/

export function crossSectionalTickers(tickers: readonly string[]) {
  return [...new Set(tickers.map((ticker) => ticker.trim().toUpperCase()).filter(Boolean))].sort()
}

export function crossSectionalUniverseError(tickers: readonly string[]) {
  const symbols = crossSectionalTickers(tickers)
  if (symbols.some((symbol) => !symbolPattern.test(symbol))) return "Проверьте обозначения акций MOEX."
  if (symbols.length < CROSS_SECTIONAL_MIN_TICKERS || symbols.length > CROSS_SECTIONAL_MAX_TICKERS) {
    return `Нужно от ${CROSS_SECTIONAL_MIN_TICKERS} до ${CROSS_SECTIONAL_MAX_TICKERS} разных акций. Сейчас выбрано ${symbols.length}.`
  }
  return ""
}

export function isCrossSectionalJob(job: Job | null | undefined) {
  return job?.type === "train_sdk" && job.config?.algorithm_id === CROSS_SECTIONAL_ALGORITHM
}

export function matchesCrossSectionalTickers(value: unknown, tickers: readonly string[]) {
  return Array.isArray(value) && value.every((ticker) => typeof ticker === "string")
    && crossSectionalTickers(value).join(",") === crossSectionalTickers(tickers).join(",")
}

export function crossSectionalJobTickers(job: Job) {
  const parameters = job.config?.parameters
  return parameters && typeof parameters === "object" && "tickers" in parameters ? parameters.tickers : null
}

export type CrossSectionalMetrics = {
  ret?: number | null
  sharpe?: number | null
  max_dd?: number | null
  n_days?: number | null
  start?: string | null
  end?: string | null
  trailing_year?: TrailingYear | null
}

export type CrossSectionalReport = {
  status?: string
  rejection_reasons?: string[]
  protocol?: { sharpe_target?: [number, number]; sharpe_target_met?: boolean }
  tickers?: string[]
  holdout?: CrossSectionalMetrics | null
  validation?: CrossSectionalMetrics | null
  stress_test?: CrossSectionalMetrics | null
  benchmarks?: Record<string, CrossSectionalMetrics | null>
  equity?: Array<{ date: string; equity: number }>
}
