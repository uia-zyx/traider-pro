import type { Job } from "@/lib/api"
import type { TrailingYear } from "@/lib/labQuality"

export const PORTFOLIO_RL_ALGORITHM = "train_portfolio_rl"
export const NOTE_TORCH_ALGORITHM = "train_note_torch"
export type LabAlgorithm = "portfolio_rl" | "note_torch"
export const LAB_ALGORITHMS = {
  portfolio_rl: { id: PORTFOLIO_RL_ALGORITHM, title: "Портфельная RL‑модель", description: "Одна политика анализирует 15–30 выбранных акций и распределяет капитал. Она может оставить часть или весь капитал в деньгах." },
  note_torch: { id: NOTE_TORCH_ALGORITHM, title: "NoteTorch", description: "Обучает политику на выбранных акциях и проверяет её на отложенных данных. Доступна для исследования." },
} as const
export const ARCHIVED_CROSS_SECTIONAL_ALGORITHM = "train_cross_sectional"
export const PORTFOLIO_RL_MIN_TICKERS = 15
export const PORTFOLIO_RL_MAX_TICKERS = 30

// Keep aligned with configs/research/cross-sectional-moex-2026.json.
export const PORTFOLIO_RL_MOEX_TICKERS = [
  "SBER", "GAZP", "LKOH", "SIBN", "MGNT", "ROSN", "NVTK", "SBERP",
  "CHMF", "ALRS", "TATN", "NLMK", "SNGSP", "IRAO", "PHOR", "GTRK",
  "SNGS", "MTSS", "KROT", "MAGN", "MOEX", "RUAL",
] as const

const symbolPattern = /^[A-Z0-9][A-Z0-9_.-]{0,31}$/

export function portfolioTickers(tickers: readonly string[]) {
  return [...new Set(tickers.map((ticker) => ticker.trim().toUpperCase()).filter(Boolean))].sort()
}

export function portfolioUniverseError(tickers: readonly string[], algorithm: LabAlgorithm = "portfolio_rl") {
  const symbols = portfolioTickers(tickers)
  if (symbols.some((symbol) => !symbolPattern.test(symbol))) return "Проверьте обозначения акций MOEX."
  if (algorithm === "note_torch") return symbols.length < 2 ? `Для NoteTorch нужны хотя бы две разные акции. Сейчас выбрано ${symbols.length}.` : ""
  if (symbols.length < PORTFOLIO_RL_MIN_TICKERS || symbols.length > PORTFOLIO_RL_MAX_TICKERS) {
    return `Нужно от ${PORTFOLIO_RL_MIN_TICKERS} до ${PORTFOLIO_RL_MAX_TICKERS} разных акций. Сейчас выбрано ${symbols.length}.`
  }
  return ""
}

export function labTrainingAlgorithm(job: Job | null | undefined): LabAlgorithm | undefined {
  if (job?.type === "train_note_torch" || (job?.type === "train_sdk" && job.config?.algorithm_id === NOTE_TORCH_ALGORITHM)) return "note_torch"
  if (job?.type === "train_sdk" && job.config?.algorithm_id === PORTFOLIO_RL_ALGORITHM) return "portfolio_rl"
}

export function isArchivedCrossSectionalJob(job: Job | null | undefined) {
  return job?.type === "train_sdk" && job.config?.algorithm_id === ARCHIVED_CROSS_SECTIONAL_ALGORITHM
}

export function matchesPortfolioTickers(value: unknown, tickers: readonly string[]) {
  return Array.isArray(value) && value.every((ticker) => typeof ticker === "string")
    && portfolioTickers(value).join(",") === portfolioTickers(tickers).join(",")
}

export function portfolioJobTickers(job: Job) {
  if (job.type === "train_note_torch") return job.config?.tickers
  const parameters = job.config?.parameters
  return parameters && typeof parameters === "object" && "tickers" in parameters ? parameters.tickers : null
}

export type PortfolioMetrics = {
  ret?: number | null
  sharpe?: number | null
  max_dd?: number | null
  n_days?: number | null
  start?: string | null
  end?: string | null
  trailing_year?: TrailingYear | null
  average_exposure?: number | null
  invested_sessions?: number | null
  action_counts?: Record<string, number>
}

export type PortfolioReport = {
  status?: string
  validation_eligible?: boolean
  selected_checkpoint?: string
  holdout_equity_file?: string
  evaluation_protocol?: { sharpe_target?: [number, number] }
  best_val?: PortfolioMetrics | null
  teacher_holdout?: PortfolioMetrics | null
  model_version?: number
  rejection_reasons?: string[]
  protocol?: { sharpe_target?: [number, number]; sharpe_target_met?: boolean }
  tickers?: string[]
  holdout?: PortfolioMetrics | null
  asset_coverage?: Record<string, {
    evaluated_rebalances: number
    invested_sessions: number
    mean_weight: number
    max_weight: number
  }>
  validation?: (PortfolioMetrics & { folds?: Array<PortfolioMetrics & { excess_ret?: number | null }> }) | null
  stress_test?: PortfolioMetrics | null
  benchmarks?: Record<string, PortfolioMetrics | null>
  equity?: Array<{ date: string; equity: number }>
}
