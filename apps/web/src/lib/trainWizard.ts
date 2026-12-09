/** Pure helpers for the Lab training wizard (easy to unit-test). */

export type WizardStep = 1 | 2 | 3 | 4

export const WIZARD_STEPS: { id: WizardStep; title: string; hint: string }[] = [
  { id: 1, title: "Скрининг", hint: "MOEX API → лучшие бумаги" },
  { id: 2, title: "Окно", hint: "Lookback и holdout" },
  { id: 3, title: "Обучение", hint: "Rank-alpha и WF" },
  { id: 4, title: "Симуляция", hint: "Прогон по датам" },
]

/** Bar sizes available for RL training (minutes). */
export const TRAIN_INTERVALS = [
  { minutes: 5, label: "5 мин" },
  { minutes: 10, label: "10 мин" },
  { minutes: 15, label: "15 мин" },
  { minutes: 30, label: "30 мин" },
  { minutes: 60, label: "1 ч" },
  { minutes: 120, label: "2 ч" },
  { minutes: 360, label: "6 ч" },
  { minutes: 720, label: "12 ч" },
] as const

export type TrainIntervalMinutes = (typeof TRAIN_INTERVALS)[number]["minutes"]

const TRAIN_INTERVAL_SET = new Set<number>(TRAIN_INTERVALS.map((t) => t.minutes))

/** Recommended defaults for rank-alpha + nested WF (honest metrics). */
export const AUTO_OPTIMUM = {
  lookbackDays: 1500,
  intervalMinutes: 10 as TrainIntervalMinutes,
  holdoutMonths: 6,
  valMonths: 2,
  timestepsScale: 1.0,
  nEnvs: 8,
  useAlpha: true,
  perTicker: 1,
  nModels: 1,
  horizon: 54,
} as const

export function daysBetween(fromIso: string, toIso: string): number | null {
  if (!fromIso || !toIso) return null
  const a = Date.parse(fromIso)
  const b = Date.parse(toIso)
  if (!Number.isFinite(a) || !Number.isFinite(b) || b <= a) return null
  return Math.max(1, Math.round((b - a) / 86_400_000))
}

/** Map calendar range → lookback_days ending "today" (or `to`). */
export function lookbackFromRange(fromIso: string, toIso?: string): number | null {
  const end = toIso && toIso.trim() ? toIso : new Date().toISOString().slice(0, 10)
  const days = daysBetween(fromIso, end)
  return days == null ? null : Math.max(60, days)
}

/** Snap arbitrary minutes to nearest allowed train interval. */
export function snapTrainInterval(minutes: number): TrainIntervalMinutes {
  const n = Math.max(1, Math.round(Number(minutes) || 30))
  if (TRAIN_INTERVAL_SET.has(n)) return n as TrainIntervalMinutes
  let best: TrainIntervalMinutes = 30
  let bestDist = Infinity
  for (const t of TRAIN_INTERVALS) {
    const d = Math.abs(t.minutes - n)
    if (d < bestDist) {
      best = t.minutes
      bestDist = d
    }
  }
  return best
}

/**
 * MOEX native cache interval to download for a train bar size.
 * Sub-10 / non-multiple-of-10 → 1m base; otherwise 10m (resampled in training).
 */
export function fetchIntervalForTrain(minutes: number): 1 | 10 {
  const m = snapTrainInterval(minutes)
  if (m < 10 || m % 10 !== 0) return 1
  return 10
}

export function trainIntervalLabel(minutes: number): string {
  const m = snapTrainInterval(minutes)
  return TRAIN_INTERVALS.find((t) => t.minutes === m)?.label ?? `${m} мин`
}

/**
 * When lookback / interval change, recompute val / holdout / timesteps
 * so the split stays proportional to the training sample.
 */
export function deriveTrainParams(
  lookbackDays: number,
  intervalMinutes: number,
): {
  holdoutMonths: number
  valMonths: number
  timestepsScale: number
  intervalMinutes: TrainIntervalMinutes
} {
  const lb = Math.max(60, Math.round(Number(lookbackDays) || 60))
  const iv = snapTrainInterval(intervalMinutes)
  const months = lb / 30

  let holdout = Math.round(months * 0.15)
  let val = Math.round(months * 0.1)
  if (months >= 6) {
    holdout = Math.max(1, holdout)
    val = Math.max(1, val)
  } else {
    holdout = Math.max(0, holdout)
    val = Math.max(0, val)
  }

  // Keep ≥ ~45% of calendar for train; never exceed sample.
  const maxSplit = Math.max(0, Math.floor(months * 0.55))
  while (holdout + val > maxSplit && holdout + val > 0) {
    if (holdout >= val && holdout > 0) holdout -= 1
    else if (val > 0) val -= 1
    else break
  }

  const barsFactor =
    (lb / AUTO_OPTIMUM.lookbackDays) * (AUTO_OPTIMUM.intervalMinutes / iv)
  const timestepsScale = Math.min(
    2.5,
    Math.max(0.25, Math.round(Math.sqrt(Math.max(0.05, barsFactor)) * 20) / 20),
  )

  return {
    holdoutMonths: holdout,
    valMonths: val,
    timestepsScale,
    intervalMinutes: iv,
  }
}

export function canLeaveStep(
  step: WizardStep,
  state: { tickers: string[]; lookbackDays: number; intervalMinutes: number },
): boolean {
  if (step === 1) return state.tickers.length >= 2
  if (step === 2) {
    return state.lookbackDays >= 60 && TRAIN_INTERVAL_SET.has(state.intervalMinutes)
  }
  // 3 → 4 and stay on 4 always allowed
  return true
}

export function clampStep(n: number): WizardStep {
  if (!Number.isFinite(n)) return 1
  return Math.min(4, Math.max(1, Math.trunc(n))) as WizardStep
}
