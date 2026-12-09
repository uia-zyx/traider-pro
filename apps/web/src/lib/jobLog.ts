/** Humanize structured job log lines (JSON from traider.logutil). */

export type TrainAgentPoint = {
  index: number
  runId: string
  ticker: string
  agent: string
  valRet: number | null
  testRet: number | null
  kind: "agent" | "trend" | "note"
}

export type ParsedJobLog = {
  text: string
  level?: string
  rawMsg: string
  agentPoint?: TrainAgentPoint
  progress?: { current: number; total: number; ticker?: string }
}

function num(v: unknown): number | null {
  const n = Number(v)
  return Number.isFinite(n) ? n : null
}

function shortRunId(runId: string): { ticker: string; agent: string } {
  const parts = runId.split("_")
  const ticker = (parts[0] || "").toUpperCase()
  const agent = parts.length > 1 ? parts.slice(1, -2).join("_") || parts[1] || runId : runId
  return { ticker, agent }
}

function fmtPct(v: number | null): string {
  if (v == null) return "—"
  const p = v * 100
  const sign = p > 0 ? "+" : ""
  return `${sign}${p.toFixed(1)}%`
}

/** Extract readable status + optional train progress from one log line. */
export function parseJobLogLine(line: string, agentIndex = 0): ParsedJobLog {
  const trimmed = line.trim()
  if (!trimmed) return { text: "", rawMsg: "" }

  let msg = trimmed
  let level: string | undefined
  try {
    if (trimmed.startsWith("{")) {
      const j = JSON.parse(trimmed) as Record<string, unknown>
      msg = String(j.msg ?? j.message ?? trimmed)
      level = j.level != null ? String(j.level) : undefined
    }
  } catch {
    msg = trimmed
  }

  // agent 3/12 ticker=SBER run_id=...
  let m = msg.match(/agent\s+(\d+)\s*\/\s*(\d+)\s+ticker=(\S+)/i)
  if (m) {
    return {
      text: `Обучение ${m[1]}/${m[2]} · ${m[3]}`,
      level,
      rawMsg: msg,
      progress: { current: Number(m[1]), total: Number(m[2]), ticker: m[3] },
    }
  }

  // agent done run_id=... val_ret=... test_ret=...
  if (/agent done/i.test(msg)) {
    const runId = msg.match(/run_id=(\S+)/i)?.[1] || ""
    const valRet = num(msg.match(/val_ret=(\S+)/i)?.[1])
    const testRet = num(msg.match(/test_ret=(\S+)/i)?.[1])
    const { ticker, agent } = shortRunId(runId)
    return {
      text: `Готово ${ticker || "?"} · ${agent || "agent"} · val ${fmtPct(valRet)} · тест ${fmtPct(testRet)}`,
      level,
      rawMsg: msg,
      agentPoint: {
        index: agentIndex,
        runId,
        ticker: ticker || "?",
        agent: agent || "agent",
        valRet,
        testRet,
        kind: "agent",
      },
    }
  }

  if (/trend done/i.test(msg)) {
    const runId = msg.match(/run_id=(\S+)/i)?.[1] || ""
    const valRet = num(msg.match(/val_ret=(\S+)/i)?.[1])
    const testRet = num(msg.match(/test_ret=(\S+)/i)?.[1])
    const { ticker, agent } = shortRunId(runId)
    return {
      text: `Тренд ${ticker || "?"} · ${agent || "trend"} · val ${fmtPct(valRet)} · тест ${fmtPct(testRet)}`,
      level,
      rawMsg: msg,
      agentPoint: {
        index: agentIndex,
        runId,
        ticker: ticker || "?",
        agent: agent || "trend",
        valRet,
        testRet,
        kind: "trend",
      },
    }
  }

  const noteValidation = msg.match(/^\s*(BC-val|\* stage[12][\w-]* best)\s+th=\S+\s+ret=(\S+)\s+sharpe=(\S+)/)
  if (noteValidation) {
    const [, checkpoint, ret, sharpe] = noteValidation
    const label = checkpoint === "BC-val" ? "Имитация" : checkpoint?.includes("stage1") ? "PPO 1" : "PPO 2"
    const valRet = num(ret)
    return {
      text: `${label} · валидация ${fmtPct(valRet)} · Sharpe ${sharpe}`,
      level,
      rawMsg: msg,
      agentPoint: { index: agentIndex, runId: `${label}-${agentIndex}`, ticker: "", agent: label, valRet, testRet: null, kind: "note" },
    }
  }

  if (/build_model/i.test(msg)) {
    const algo = msg.match(/algo=(\S+)/)?.[1]
    return { text: algo ? `Сборка модели · ${algo}` : "Сборка модели", level, rawMsg: msg }
  }
  if (/data prep failed/i.test(msg)) {
    return { text: "Ошибка данных — тикер пропущен", level: level || "ERROR", rawMsg: msg }
  }
  if (/sweep_start|train_rl/i.test(msg)) {
    return { text: "Старт обучения", level, rawMsg: msg }
  }
  if (/leaderboard|portfolio/i.test(msg) && /written|saved|done/i.test(msg)) {
    return { text: "Итоги записаны", level, rawMsg: msg }
  }

  // Fallback: first ~72 chars of message, no JSON chrome
  const clean = msg.replace(/\s+/g, " ").trim()
  return {
    text: clean.length > 72 ? `${clean.slice(0, 70)}…` : clean,
    level,
    rawMsg: msg,
  }
}

export function summarizeJobLogs(lines: string[]): {
  status: string
  progress: { current: number; total: number; ticker?: string } | null
  points: TrainAgentPoint[]
  recent: string[]
} {
  const recent: string[] = []
  const points: TrainAgentPoint[] = []
  let progress: { current: number; total: number; ticker?: string } | null = null
  let status = ""

  for (const line of lines) {
    const parsed = parseJobLogLine(line, points.length + 1)
    if (!parsed.text) continue
    status = parsed.text
    recent.push(parsed.text)
    if (parsed.progress) progress = parsed.progress
    if (parsed.agentPoint) {
      points.push({ ...parsed.agentPoint, index: points.length + 1 })
      if (progress) {
        progress = {
          ...progress,
          current: Math.max(progress.current, points.filter((p) => p.kind === "agent").length),
        }
      }
    }
  }

  return {
    status: status || "Ожидание…",
    progress,
    points,
    recent: recent.slice(-24),
  }
}
