const BASE = (import.meta.env.VITE_API_BASE ?? "").replace(/\/$/, "")

function formatApiDetail(detail: unknown): string {
  if (typeof detail === "string") return detail
  if (Array.isArray(detail)) {
    return detail
      .map((d) => {
        if (d && typeof d === "object" && "msg" in d) {
          const loc = Array.isArray((d as { loc?: unknown }).loc)
            ? (d as { loc: unknown[] }).loc.join(".")
            : ""
          return loc ? `${loc}: ${(d as { msg: string }).msg}` : String((d as { msg: string }).msg)
        }
        return JSON.stringify(d)
      })
      .join("; ")
  }
  if (detail && typeof detail === "object") return JSON.stringify(detail)
  return String(detail ?? "request failed")
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, init)
  if (!res.ok) {
    let detail: unknown = res.statusText
    try {
      const body = await res.json()
      detail = body.detail ?? body
    } catch {
      /* ignore */
    }
    throw new Error(formatApiDetail(detail))
  }
  if (res.status === 204) return undefined as T
  return res.json() as Promise<T>
}

export type JobType =
  | "train_alpha"
  | "train_alpha_rank"
  | "nested_wf_rank"
  | "policy_benchmark"
  | "backtest_alpha"
  | "build_features"
  | "screen_universe"
  | "screen_speculate"
  | "train_rl"
  | "train_rl_sweep"
  | "backtest_rl"
  | "train_note_torch"
  | "train_sdk"

export type Job = {
  id: string
  type: JobType
  status: "queued" | "running" | "completed" | "failed" | "stopped"
  created_at: string
  started_at?: string | null
  finished_at?: string | null
  pid?: number | null
  exit_code?: number | null
  error?: string | null
  log_path?: string | null
  result_path?: string | null
  config: Record<string, unknown>
}

export type TickerInfo = {
  ticker: string
  path?: string
  source?: string
  rows?: number | null
  from?: string
  to?: string
}

export type Candle = {
  time: number
  open: number
  high: number
  low: number
  close: number
  volume: number
}

export type ModelInfo = {
  id: string
  name: string
  path: string
  size: number
  mtime: number
  kind: string
  run_name?: string | null
  backend?: string | null
  tickers?: string[] | null
  n_features?: number | null
  cv_auc_mean?: number | null
  holdout?: Record<string, unknown> | null
  feature_version?: string | null
  meta?: Record<string, unknown> | null
}

export type ModelCatalogEntry = {
  id: string
  name: string
  algorithm_id: string
  kind: "alpha" | "portfolio_rl" | "note_torch" | "cross_sectional" | "rl"
  finished_at: string | null
  tickers?: string[]
  status: "validated" | "research_candidate" | "rejected" | "archived"
  capabilities: { manual: boolean; signal: boolean; auto: boolean; real_auto?: boolean }
  job_id?: string
  holdout?: { ret?: number | null; sharpe?: number | null; max_dd?: number | null; n_days?: number | null } | null
  reason?: string
}

export type RlExecution = {
  fee_rate?: number
  slippage?: number
  overnight_borrow_rate?: number
  overnight_short_rate?: number
}

export type RlRow = {
  rank?: number
  run_id: string
  ticker?: string
  agent?: string
  algo?: string
  policy?: string | null
  ok?: boolean
  error?: string | null
  selected?: boolean
  selected_timesteps?: number | null
  checkpoint_validation?: Array<{ timesteps: number; sharpe: number; stability_sharpe: number | null; passes_validation: boolean }>
  val_ok?: boolean
  val_sharpe?: number | null
  val_stability_sharpe?: number | null
  val_ret?: number | null
  val_max_dd?: number | null
  val_buy_hold_ret?: number | null
  val_benchmark_ret?: number | null
  val_benchmark_sharpe?: number | null
  val_n_orders?: number | null
  val_n_trades?: number | null
  val_windows?: Array<{ start: number; end: number; n_days: number; sharpe: number }>
  test_ok?: boolean
  ret?: number | null
  ann_ret?: number | null
  max_dd?: number | null
  sharpe?: number | null
  n_trades?: number | null
  n_orders?: number | null
  buy_hold_ret?: number | null
  benchmark_ret?: number | null
  benchmark_sharpe?: number | null
  turnover?: number | null
  fees_paid?: number | null
  overnight_paid?: number | null
  bankrupt?: boolean
  sim_dir?: string | null
}

export type RlLeaderboard = {
  ok?: boolean
  error?: string | null
  created_at?: string
  selection?: string
  tickers?: string[]
  n_models?: number
  best?: RlRow | null
  models?: RlRow[]
  execution?: RlExecution
  coverage?: Array<{
    ticker: string
    trained_agents: number
    validated_agents: number
    requested_agents: number
    portfolio_included: boolean
    exclusion: string | null
  }>
  portfolio?: {
    ret?: number | null
    ann_ret?: number | null
    max_dd?: number | null
    sharpe?: number | null
    buy_hold_avg_ret?: number | null
    n_days?: number | null
    n_tickers?: number | null
    trailing_year?: import("@/lib/labQuality").TrailingYear | null
    tickers?: string[]
    ok?: boolean
    error?: string | null
    out_dir?: string | null
  }
}

export const api = {
  health: () => request<{ ok: boolean; version: string }>("/api/health"),
  package: () =>
    request<{ name: string; version: string; mode: string; rl: boolean }>("/api/meta/package"),
  alphaDefault: () => request<Record<string, unknown>>("/api/meta/alpha-default"),
  portfolioDefault: () => request<Record<string, unknown>>("/api/meta/portfolio-default"),
  tradeSignals: () =>
    request<{
      signals: Array<{
        id: string
        label: string
        kind: string
        description?: string
        checkpoint?: { ready?: boolean; path?: string }
      }>
      default: string
    }>("/api/meta/signals"),
  platformPrefs: () =>
    request<{
      watch_tickers: string[]
      trade_tickers: string[]
      default_leverage: number
      virtual_cash: number
      default_signal: string
      sim_lookback_days: number
      order_qty_lots: number
      notes?: string
      updated_at?: string
      path?: string
    }>("/api/prefs/platform"),
  savePlatformPrefs: (body: Record<string, unknown>) =>
    request<Record<string, unknown>>("/api/prefs/platform", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  listJobs: () => request<Job[]>("/api/jobs"),
  getJob: (id: string) => request<Job>(`/api/jobs/${id}`),
  createJob: (type: JobType, config: Record<string, unknown>) =>
    request<Job>("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ type, config }),
    }),
  stopJob: (id: string) => request<Job>(`/api/jobs/${id}/stop`, { method: "POST" }),
  jobResult: (id: string) => request<Record<string, unknown>>(`/api/jobs/${id}/result`),
  eventsUrl: (id: string) => `${BASE}/api/jobs/${id}/events`,
  listTickers: () => request<TickerInfo[]>("/api/data/tickers"),
  tqbrBoard: () =>
    request<{ n: number; instruments: Array<Record<string, unknown>> }>("/api/data/tqbr_board"),
  liveUniverse: (opts?: { q?: string; limit?: number; force?: boolean }) => {
    const q = new URLSearchParams()
    if (opts?.q) q.set("q", opts.q)
    if (opts?.limit != null) q.set("limit", String(opts.limit))
    if (opts?.force != null) q.set("force", opts.force ? "true" : "false")
    const s = q.toString()
    return request<{
      n: number
      total?: number
      board_n?: number
      bcs_n?: number
      sources?: Record<string, string>
      instruments: Array<{
        ticker: string
        name?: string
        lot?: number
        price?: number | null
        lot_cost?: number | null
        discount?: number
        bcs?: boolean
        source?: string
      }>
    }>(`/api/live/universe${s ? `?${s}` : ""}`)
  },
  ohlc: (
    ticker: string,
    limit = 3000,
    opts?: { interval?: number; fetch?: boolean; lookback_days?: number },
  ) => {
    const q = new URLSearchParams()
    q.set("limit", String(limit))
    if (opts?.interval != null) q.set("interval", String(opts.interval))
    if (opts?.fetch) q.set("fetch", "true")
    if (opts?.lookback_days != null) q.set("lookback_days", String(opts.lookback_days))
    return request<{
      ticker: string
      candles: Candle[]
      count: number
      interval?: number
      interval_label?: string
      source?: string
    }>(`/api/data/${encodeURIComponent(ticker)}/ohlc?${q}`)
  },
  fetchTickers: (
    tickers: string[],
    opts?: { source?: "moex" | "bcs"; lookback_days?: number; interval?: number },
  ) =>
    request<{
      source?: string
      results: Array<{
        ticker: string
        ok: boolean
        error?: string
        rows?: number
        source?: string
      }>
    }>("/api/data/fetch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tickers,
        source: opts?.source || "moex",
        lookback_days: opts?.lookback_days ?? 400,
        interval: opts?.interval ?? 10,
      }),
    }),
  upload: async (ticker: string, file: File) => {
    const fd = new FormData()
    fd.append("ticker", ticker)
    fd.append("file", file)
    return request<{ ok: boolean; ticker: string; path: string }>("/api/data/upload", {
      method: "POST",
      body: fd,
    })
  },
  listModels: (kind?: string) =>
    request<ModelInfo[]>(`/api/models${kind ? `?kind=${encodeURIComponent(kind)}` : ""}`),
  listModelCatalog: () => request<ModelCatalogEntry[]>("/api/models/catalog"),
  scoreCatalogModel: (id: string, options?: { tickers?: string[]; lookback_days?: number; series_ticker?: string; series_limit?: number }) =>
    request<{
      ok: boolean
      model: string
      signal?: string
      scored_at?: number
      rows: Array<{ ticker: string; score: number; close?: number; time?: number }>
      series?: Array<{ time: number; score: number; close?: number }>
    }>("/api/models/catalog/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...options, id }),
    }),
  getModel: (id: string) =>
    request<ModelInfo>(`/api/models/by-id?id=${encodeURIComponent(id)}`),
  getModelMetrics: (id: string) =>
    request<{ id: string; metrics: Record<string, unknown> | null }>(
      `/api/models/by-id/metrics?id=${encodeURIComponent(id)}`,
    ),
  deleteModel: (id: string) =>
    request<{ ok: boolean }>(`/api/models/by-id?id=${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),
  labQuality: () => request<import("@/lib/labQuality").LabQuality>("/api/lab/quality"),
  pipelineStatus: () =>
    request<{
      ok: boolean
      speculate: {
        path?: string | null
        n?: number
        tickers?: string[]
        screen?: Array<Record<string, unknown>>
        params?: Record<string, unknown>
      }
      trade_tickers?: string[]
      default_signal?: string
    }>("/api/pipeline/status"),
  pipelineScreen: (body?: {
    top_n?: number
    min_median_volume?: number
    min_bars?: number
    interval?: "1h" | "1d"
    min_valtoday?: number
    force_board?: boolean
    apply?: boolean
  }) =>
    request<{
      ok: boolean
      tickers?: string[]
      n?: number
      screen?: Array<Record<string, unknown>>
      out?: string
    }>("/api/pipeline/screen", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    }),
  pipelineApply: (body: {
    tickers: string[]
    also_watch?: boolean
    default_signal?: "alpha" | "note_torch"
  }) =>
    request<{
      ok: boolean
      trade_tickers: string[]
      n: number
      default_signal?: string
    }>("/api/pipeline/apply", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  llmStatus: () =>
    request<{ ok: boolean; base_url?: string; model?: string; error?: string }>("/api/llm/status"),
  llmAssess: (body: {
    ticker: string
    interval?: number
    price?: number | null
    alpha_score?: number | null
    bar_time?: number | null
    mode?: "advisor" | "trade"
    provider?: "auto" | "openai-compat" | "heuristic"
  }) =>
    request<{
      ok: boolean
      side?: "BUY" | "HOLD" | "SELL"
      confidence?: number
      summary?: string
      points?: string[]
      risks?: string[]
      news?: Array<{ title: string; url?: string | null; source?: string; published?: string | null }>
      provider?: string
      model?: string
      interval?: number
      error?: string
      llm_error?: string
    }>("/api/llm/assess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider: "auto", ...body }),
    }),
  rlDefault: () =>
    request<{
      ticker?: string
      tickers?: string[]
      n_models?: number
      per_ticker_models?: number
      holdout_months?: number
      lookback_days?: number
      interval_minutes?: number
      val_months?: number
      timesteps_scale?: number
      n_envs?: number
      use_alpha?: boolean
      execution?: RlExecution
    }>("/api/meta/rl-default"),
  rlLeaderboard: () => request<RlLeaderboard>("/api/models/rl/leaderboard"),
  rlPortfolioEquity: () =>
    request<{ time: number[]; equity: number[]; n: number }>("/api/models/rl/portfolio/equity"),
  rlSqueeze: () =>
    request<{
      ok: boolean
      best?: Record<string, unknown> | null
      best_path?: string
      recipe_path?: string
      recipe?: Record<string, unknown>
      portfolio?: Record<string, unknown> | null
      top_models?: Array<Record<string, unknown>>
      n_models?: number
      next_steps?: string[]
      error?: string
    }>("/api/models/rl/squeeze", { method: "POST" }),
  adminOverview: (adminToken?: string) =>
    request<Record<string, unknown>>("/api/admin/overview", {
      headers: adminToken ? { "X-Admin-Token": adminToken } : undefined,
    }),
  adminSaveSecrets: (values: Record<string, string | null>, adminToken?: string) =>
    request<{ ok: boolean }>("/api/admin/secrets", {
      method: "PUT",
      headers: {
        "Content-Type": "application/json",
        ...(adminToken ? { "X-Admin-Token": adminToken } : {}),
      },
      body: JSON.stringify({ values }),
    }),
  liveStatus: () => request<Record<string, unknown>>("/api/live/status"),
  liveConnect: (opts?: Record<string, unknown>) =>
    request<Record<string, unknown>>("/api/live/connect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(opts || {}),
    }),
  liveDisconnect: () =>
    request<Record<string, unknown>>("/api/live/disconnect", { method: "POST" }),
  livePositions: () => request<unknown[]>("/api/live/positions"),
  livePortfolio: () => request<Record<string, unknown>>("/api/live/portfolio"),
  liveSubscribe: (tickers: string[], depth = 20) =>
    request<Record<string, unknown>>("/api/live/subscribe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tickers, depth, class_code: "TQBR" }),
    }),
  liveOrderbook: () => request<Record<string, unknown>>("/api/live/orderbook"),
  livePlaceOrder: (body: Record<string, unknown>) =>
    request<Record<string, unknown>>("/api/live/orders", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  liveClosePosition: (body: Record<string, unknown>) =>
    request<Record<string, unknown>>("/api/live/close", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  liveResetVirtual: (cash?: number) =>
    request<Record<string, unknown>>("/api/live/virtual/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cash: cash ?? undefined }),
    }),
  liveOrders: () => request<unknown[]>("/api/live/orders"),
  livePaperTrace: () => request<Record<string, unknown>>("/api/live/paper-trace"),
  liveMargin: (tickers?: string) =>
    request<Record<string, unknown>>(
      tickers ? `/api/live/margin?tickers=${encodeURIComponent(tickers)}` : "/api/live/margin",
    ),
  liveDiscounts: () => request<Record<string, unknown>>("/api/live/discounts"),
  liveDiscountsRefresh: () =>
    request<Record<string, unknown>>("/api/live/discounts/refresh", { method: "POST" }),
  autoLiveStatus: () => request<Record<string, unknown>>("/api/live/auto/status"),
  autoLiveScore: (body?: Record<string, unknown>) =>
    request<Record<string, unknown>>("/api/live/auto/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    }),
  autoLivePropose: (body?: Record<string, unknown>) =>
    request<{
      ok?: boolean
      equity?: number
      cash?: number
      cash_source?: string
      trading_mode?: string
      connected?: boolean
      model_path?: string
      engine?: Record<string, unknown>
      weights?: Record<string, number>
      targets?: Array<Record<string, unknown>>
      orders?: Array<Record<string, unknown>>
      n_orders?: number
      note?: string
      scored_at?: number
    }>("/api/live/auto/propose", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    }),
  autoLiveExecute: (body?: { dry_run?: boolean; allow_real?: boolean; orders?: unknown[] }) =>
    request<Record<string, unknown>>("/api/live/auto/execute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || { dry_run: true }),
    }),
  autoLiveStart: (body?: {
    model_id?: string
    model?: string
    tickers?: string[]
    lookback_days?: number
    interval_sec?: number
    dry_run?: boolean
    allow_real?: boolean
    signal?: string
    auto_leverage?: boolean
    leverage?: number
    weight_mode?: string
    topk?: number
    use_meta_size?: boolean
    rebalance_every?: number
  }) =>
    request<Record<string, unknown>>("/api/live/auto/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    }),
  autoLiveStop: () =>
    request<Record<string, unknown>>("/api/live/auto/stop", { method: "POST" }),
  autoLiveRunOnce: (body?: {
    model_id?: string
    model?: string
    tickers?: string[]
    lookback_days?: number
    dry_run?: boolean
    allow_real?: boolean
    signal?: string
  }) =>
    request<Record<string, unknown>>("/api/live/auto/run-once", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    }),
  autoLiveSimulate: (body: {
    date_from: string
    date_to: string
    model_id?: string
    model?: string
    tickers?: string[]
    lookback_days?: number
    signal?: string
    cash?: number
    weight_mode?: string
    topk?: number
    use_meta_size?: boolean
    rebalance_every?: number
    auto_leverage?: boolean
    leverage?: number
  }) =>
    request<{
      ok?: boolean
      run_id: string
      metrics?: Record<string, unknown>
      trades?: Array<Record<string, unknown>>
      trades_total?: number
      equity?: { time: number[]; equity: number[]; n: number } | null
    }>("/api/live/auto/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  liveBuyable: (opts?: { cash?: number; tickers?: string; limit?: number }) => {
    const q = new URLSearchParams()
    if (opts?.cash != null) q.set("cash", String(opts.cash))
    if (opts?.tickers) q.set("tickers", opts.tickers)
    if (opts?.limit != null) q.set("limit", String(opts.limit))
    const s = q.toString()
    return request<{
      cash: number
      n: number
      skipped?: number
      universe_n?: number
      buyable: Array<{
        ticker: string
        name?: string
        price: number
        lot: number
        lot_cost: number
        max_lots: number
        max_shares?: number
        price_source?: string
        lot_source?: string
      }>
      sources?: Record<string, string>
      note?: string
    }>(s ? `/api/live/buyable?${s}` : "/api/live/buyable")
  },
  listSims: () =>
    request<
      Array<{
        id: string
        path: string
        mtime: number
        ret?: number
        sharpe?: number
        max_dd?: number
        n_trades?: number
        n_tickers?: number
        model_path?: string
        holdout_cut?: string
        created_at?: string
        has_trades?: boolean
        has_equity?: boolean
        legacy?: boolean
      }>
    >("/api/sims"),
  getSim: (id: string) =>
    request<{
      id: string
      path: string
      metrics: Record<string, unknown>
      files: { equity: boolean; trades: boolean; weights: boolean }
    }>(`/api/sims/${encodeURIComponent(id)}`),
  simEquity: (id: string) =>
    request<{ time: number[]; equity: number[]; n: number }>(
      `/api/sims/${encodeURIComponent(id)}/equity`,
    ),
  simTrades: (id: string, limit = 500, offset = 0) =>
    request<{
      trades: Array<Record<string, unknown>>
      total: number
      offset: number
      limit: number
    }>(`/api/sims/${encodeURIComponent(id)}/trades?limit=${limit}&offset=${offset}`),
}

export function subscribeJobEvents(
  id: string,
  handlers: {
    onOpen?: () => void
    onLog?: (line: string) => void
    onStatus?: (job: Job) => void
    onDone?: (job: Job) => void
    onError?: (err: unknown) => void
  },
): () => void {
  const es = new EventSource(api.eventsUrl(id))
  es.onopen = () => handlers.onOpen?.()
  es.addEventListener("log", (ev) => {
    try {
      const data = JSON.parse((ev as MessageEvent).data)
      handlers.onLog?.(data.line)
    } catch (e) {
      handlers.onError?.(e)
    }
  })
  es.addEventListener("status", (ev) => {
    try {
      handlers.onStatus?.(JSON.parse((ev as MessageEvent).data))
    } catch (e) {
      handlers.onError?.(e)
    }
  })
  es.addEventListener("done", (ev) => {
    try {
      handlers.onDone?.(JSON.parse((ev as MessageEvent).data))
    } catch (e) {
      handlers.onError?.(e)
    }
    es.close()
  })
  es.onerror = (e) => handlers.onError?.(e)
  return () => es.close()
}
