/** Pure helpers for Lab training-quality UI. */

export type Readiness = {
  score: number
  label: string
  detail: string
  parts?: Record<string, number>
}

export type LabQuality = {
  architecture?: string
  readiness: Readiness
  summary: {
    mean_sharpe?: number | null
    mean_ret?: number | null
    median_ret?: number | null
    frac_positive?: number | null
    mean_test_rank_ic?: number | null
    n_folds?: number | null
    criterion_sharpe_ge_1?: boolean
    cv_rank_ic_mean?: number | null
    holdout_rank_ic?: number | null
    blend_sharpe?: number | null
    blend_criterion?: boolean | null
    score_basis?: "blend" | "alpha_wf" | string | null
  }
  charts: {
    fold_tags: string[]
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
