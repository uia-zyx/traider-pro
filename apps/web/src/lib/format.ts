export function pct(x?: number | null, d = 1) {
  if (x == null || !Number.isFinite(x)) return "—"
  return `${(x * 100).toFixed(d)}%`
}

export function num(x?: number | null, d = 2) {
  if (x == null || !Number.isFinite(x)) return "—"
  return x.toFixed(d)
}

export function toNum(v: unknown): number | undefined {
  const n = typeof v === "number" ? v : Number(v)
  return Number.isFinite(n) ? n : undefined
}

export function money(x?: number | null) {
  if (x == null || !Number.isFinite(x)) return "—"
  return `${Math.round(x).toLocaleString("ru-RU")} ₽`
}

export function tone(x?: number | null): "buy" | "sell" | "muted" {
  if (x == null || !Number.isFinite(x)) return "muted"
  return x >= 0 ? "buy" : "sell"
}

/** Format unix seconds → dd.mm.yy */
export function fmtDate(ts?: number | null) {
  if (ts == null || !Number.isFinite(ts)) return ""
  const d = new Date(ts * 1000)
  if (Number.isNaN(d.getTime())) return ""
  const dd = String(d.getDate()).padStart(2, "0")
  const mm = String(d.getMonth() + 1).padStart(2, "0")
  const yy = String(d.getFullYear()).slice(-2)
  return `${dd}.${mm}.${yy}`
}

/** Period hint from equity times and optional n_days / holdout months. */
export function periodHint(opts: {
  times?: number[]
  nDays?: number | null
  holdoutMonths?: number | null
  annRet?: number | null
}) {
  const parts: string[] = []
  const t = opts.times || []
  if (t.length >= 2) {
    const a = fmtDate(t[0])
    const b = fmtDate(t[t.length - 1])
    if (a && b) parts.push(`${a}–${b}`)
  }
  if (opts.nDays != null && Number.isFinite(opts.nDays) && opts.nDays > 0) {
    parts.push(`${Math.round(opts.nDays)} дн`)
  } else if (opts.holdoutMonths != null && opts.holdoutMonths > 0 && !parts.length) {
    parts.push(`holdout ${opts.holdoutMonths}м`)
  }
  if (opts.annRet != null && Number.isFinite(opts.annRet)) {
    parts.push(`год ${pct(opts.annRet)}`)
  }
  return parts.join(" · ") || "период неизвестен"
}
