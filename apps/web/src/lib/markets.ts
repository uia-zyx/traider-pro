import { request, type Candle } from "@/lib/api"

export type MarketProvider = {
  id: string
  name: string
  market: "equities" | "crypto"
  examples: string[]
  intervals: string[]
}

export type MarketSeries = {
  provider: string
  symbol: string
  interval: string
  source: "exchange" | "archive"
  candles: Candle[]
}

export const marketApi = {
  providers: (signal: AbortSignal) =>
    request<{ providers: MarketProvider[] }>("/api/markets/providers", { signal }),
  candles: (provider: string, symbol: string, interval: string, signal: AbortSignal) => {
    const query = new URLSearchParams({ provider, symbol, interval, limit: "200" })
    return request<MarketSeries>(`/api/markets/candles?${query}`, { signal })
  },
}
