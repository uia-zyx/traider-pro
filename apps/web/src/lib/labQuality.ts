/** Pure helpers for Lab training-quality UI. */

export type Readiness = {
  score: number
  label: string
  detail: string
  parts?: Record<string, number>
}

export type TrailingYear = {
  start: string
  end: string
  n_days: number
  ret: number
  max_dd: number
}

export type LabQuality = {
  architecture?: string
  readiness: Readiness
  summary: {
    mean_sharpe?: number | null
    trailing_year?: TrailingYear | null
    mean_ret?: number | null
    median_ret?: number | null
    frac_positive?: number | null
    mean_test_rank_ic?: number | null
    n_folds?: number | null
    criterion_sharpe_ge_1?: boolean
    cv_rank_ic_mean?: number | null
    holdout_rank_ic?: number | null
    oos_sharpe?: number | null
    oos_days?: number | null
    oos_trades?: number | null
    oos_folds?: number | null
    target_min_days?: number
    target_min_trades?: number
    target_min_folds?: number
    target_sharpe_min?: number
    target_sharpe_max?: number
    target_status?: "unverified" | "below" | "reached"
    blend_sharpe?: number | null
    blend_criterion?: boolean | null
    score_basis?: "blend" | "alpha_wf" | string | null
  }
  charts: {
    fold_tags: string[]
    fold_times?: number[]
    fold_sharpes: number[]
    fold_rets: number[]
    fold_ics: number[]
    cv_rank_ics: number[]
  }
  board: Array<{
    id: string
    fold?: number
    period: string
    ret?: number | null
    sharpe?: number | null
    max_dd?: number | null
    test_rank_ic?: number | null
    n_trades?: number | null
  }>
  model_path?: string | null
  wf_path?: string | null
}

export function readinessTone(score: number): "buy" | "sell" | "muted" {
  if (score >= 75) return "buy"
  if (score >= 55) return "muted"
  return "sell"
}

export function formatIc(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—"
  return v.toFixed(3)
}

export function formatSharpe(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—"
  return v.toFixed(2)
}
