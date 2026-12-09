import { api } from "@/lib/api"

export type EnsureDataResult = {
  missing: string[]
  fetched: string[]
  failed: Array<{ ticker: string; error: string }>
}

/** Скачивает OHLC для тикеров, которых ещё нет в локальном кэше. */
export async function ensureTickersCached(
  tickers: string[],
  opts?: { interval?: number; lookback_days?: number; source?: "moex" | "bcs" },
): Promise<EnsureDataResult> {
  const clean = [...new Set(tickers.map((t) => t.trim().toUpperCase()).filter(Boolean))]
  if (!clean.length) return { missing: [], fetched: [], failed: [] }

  const have = new Set((await api.listTickers()).map((t) => t.ticker.toUpperCase()))
  const missing = clean.filter((t) => !have.has(t))
  if (!missing.length) return { missing: [], fetched: [], failed: [] }

  const res = await api.fetchTickers(missing, {
    source: opts?.source || "moex",
    lookback_days: opts?.lookback_days ?? 400,
    interval: opts?.interval ?? 10,
  })

  const fetched: string[] = []
  const failed: Array<{ ticker: string; error: string }> = []
  for (const row of res.results || []) {
    if (row.ok) fetched.push(row.ticker)
    else failed.push({ ticker: row.ticker, error: row.error || "ошибка" })
  }
  return { missing, fetched, failed }
}
