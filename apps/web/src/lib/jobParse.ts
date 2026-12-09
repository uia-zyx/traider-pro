/** Парсинг полезных сигналов из логов train/eval без показа сырого текста. */

export type ParsedJobSignals = {
  trainSteps: number | null
  epRet: number | null
  hit10: number | null
  hit40: number | null
  portfolio: number | null
  optunaTrial: number | null
  liveRet: number | null
  phaseHint: string | null
  metrics: Record<string, unknown> | null
}

export function emptySignals(): ParsedJobSignals {
  return {
    trainSteps: null,
    epRet: null,
    hit10: null,
    hit40: null,
    portfolio: null,
    optunaTrial: null,
    liveRet: null,
    phaseHint: null,
    metrics: null,
  }
}

export function parseLogLines(lines: string[]): ParsedJobSignals {
  const out = emptySignals()
  for (const line of lines) {
    const t = line.trim()

    const stepsM = t.match(/\[train\]\s+steps=([\d,\s]+)/i)
    if (stepsM) {
      out.trainSteps = Number(stepsM[1].replace(/[,\s]/g, ""))
      out.phaseHint = "обучение"
    }

    const epM = t.match(/ep_ret≈([+\-]?\d+(?:\.\d+)?)%/i)
    if (epM) out.epRet = Number(epM[1]) / 100

    const h10 = t.match(/hit10=(\d+(?:\.\d+)?)%/i)
    if (h10) out.hit10 = Number(h10[1]) / 100
    const h40 = t.match(/hit40=(\d+(?:\.\d+)?)%/i)
    if (h40) out.hit40 = Number(h40[1]) / 100

    const portM = t.match(/portfolio≈([\d,\s]+)/i)
    if (portM) out.portfolio = Number(portM[1].replace(/[,\s]/g, ""))

    const optM = t.match(/\[(?:sim-)?optuna\]\s+trial=(\d+)/i)
    if (optM) {
      out.optunaTrial = Number(optM[1])
      out.phaseHint = t.includes("sim-optuna") ? "sim-optuna" : "optuna"
    }
    if (t.includes("[sim-optuna]") && t.includes("best trial")) out.phaseHint = "sim-optuna · лучший"
    if (t.includes("[optuna]") && t.includes("best trial") && !t.includes("sim-optuna")) {
      out.phaseHint = "optuna · лучший"
    }
    if (t.includes("[live_trace]")) {
      out.phaseHint = "live sim"
      const lr = t.match(/ret=([+\-]?\d+(?:\.\d+)?)%/i)
      if (lr) out.liveRet = Number(lr[1]) / 100
    }
    if (t.includes("[eval/")) out.phaseHint = "оценка"
    if (t.includes("preparing") || t.includes("[traider]")) out.phaseHint = out.phaseHint || "подготовка"

    if (t.startsWith("{") && (t.includes("hit10") || t.includes('"ret"'))) {
      try {
        const obj = JSON.parse(t) as Record<string, unknown>
        const payload =
          obj.result && typeof obj.result === "object"
            ? (obj.result as Record<string, unknown>)
            : obj.optuna && typeof obj.optuna === "object"
              ? (obj.optuna as Record<string, unknown>)
              : obj
        if ("ret" in payload || "hit10" in payload || "equity" in payload) {
          out.metrics = payload
        }
        if (obj.ok === true && obj.result) out.phaseHint = "готово"
      } catch {
        /* ignore */
      }
    }
  }
  return out
}

export function estimateTrainProgress(
  signals: ParsedJobSignals,
  totalTimesteps: number,
  optuna?: { enabled: boolean; trial: number | null; nTrials: number; phase?: string | null },
): { pct: number; indeterminate: boolean; label: string } {
  if (optuna?.enabled) {
    const n = Math.max(1, optuna.nTrials)
    const trial = optuna.trial ?? 0
    if (optuna.phase === "final") {
      const stepPct = signals.trainSteps != null ? (signals.trainSteps / Math.max(1, totalTimesteps)) * 100 : 0
      const pct = 85 + Math.min(14, stepPct * 0.15)
      return { pct, indeterminate: signals.trainSteps == null, label: "Финальное обучение после Optuna" }
    }
    if (optuna.phase === "completed") {
      return { pct: 100, indeterminate: false, label: "Optuna завершена" }
    }
    const base = (trial / n) * 85
    return {
      pct: Math.min(84, base + 2),
      indeterminate: optuna.trial == null,
      label: `Optuna: trial ${trial + 1} / ${n}`,
    }
  }
  if (signals.trainSteps != null && totalTimesteps > 0) {
    const pct = Math.min(99, (signals.trainSteps / totalTimesteps) * 100)
    return { pct, indeterminate: false, label: `Шаги ${signals.trainSteps.toLocaleString("ru-RU")} / ${totalTimesteps.toLocaleString("ru-RU")}` }
  }
  return { pct: 8, indeterminate: true, label: "Подготовка данных и модели…" }
}
