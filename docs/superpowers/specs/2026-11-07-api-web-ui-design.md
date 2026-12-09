# Design: Traider API + Vue Web UI

Date: 2026-11-07  
Status: approved (brainstorm)

## Goal

Expose the existing `traider` SDK through a FastAPI library and a separate Vue 3 TypeScript UI (shadcn-vue + Tailwind + lightweight-charts), without rebuilding the `traider:latest` image. Support training, simulation, data management, model/metrics browsing, and a live-trading template page.

## Decisions (locked)

| Topic | Choice |
|-------|--------|
| UI kit | shadcn-vue + Tailwind + lucide icons (no emoji) |
| Charts | TradingView `lightweight-charts` |
| Deploy | Two compose services: `api` on `traider:latest`, `ui` on Node |
| Job runner | Subprocess (`traider train` / `traider eval`) from API |
| Themes | `blue` (light + blue accent) and `dark` |
| Image | Reuse `traider:latest`; install FastAPI/uvicorn at container start |

## Architecture

```
apps/web (Vue)  --REST + SSE-->  api service (FastAPI, image traider:latest)
                                      |
                                      +-- subprocess: traider train -c <job.json>
                                      +-- subprocess: traider eval --split sim
                                      +-- volumes: data/, checkpoints/, logs/, configs/
                                      +-- LiveBroker stub endpoints
```

- **`traider.api`**: installable Python package (part of `traider`) with FastAPI app factory, routers, job manager, data/model readers.
- **`apps/web`**: Vue 3 + Vite + TS + Vue Router + Pinia + shadcn-vue.
- Existing `trainer` / `sim` compose services remain for CLI-only runs.
- No new Docker image build for traider; `api` uses `image: traider:latest` and an entrypoint that `uv pip install`s API deps into the existing venv if missing.

## Repository layout

```
traider/
  api/
    __init__.py
    app.py              # create_app()
    deps.py
    jobs.py             # JobManager (subprocess, one GPU job)
    schemas.py
    routers/
      jobs.py
      data.py
      models.py
      live.py
      health.py
apps/web/
  package.json
  vite.config.ts
  src/
    main.ts
    App.vue
    router/
    stores/
    views/              # Train, Sim, Live, Data, Models
    components/
    lib/                # api client, chart helpers, theme
    styles/
scripts/
  api-entrypoint.sh
docker-compose.yml      # + api, ui services
```

## API contract

Base path: `/api`. CORS open to UI origin in dev.

### Health
- `GET /api/health` → `{ ok: true, version }`

### Jobs
- `POST /api/jobs`  
  Body: `{ "type": "train" | "sim", "config": TrainingJob | { "checkpoint"?: string, "split"?: "sim"|"val" } }`  
  → `{ "id", "type", "status": "queued"|"running"|"completed"|"failed"|"stopped", "created_at" }`  
  Constraint: at most one `running` GPU job; second start returns `409`.
- `GET /api/jobs` → list (newest first, capped)
- `GET /api/jobs/{id}` → status, pid, exit_code, metrics path, log tail summary
- `POST /api/jobs/{id}/stop` → SIGTERM then SIGKILL; → updated job
- `GET /api/jobs/{id}/events` → **SSE** stream: `{ event, progress?, line?, metrics? }`

Job implementation:
- Persist job JSON under `logs/api/jobs/{id}/job.json` and stdout/stderr to `run.log`.
- Train: write config to temp/job path, run `traider train -c ...`.
- Sim: run `traider eval --split sim --checkpoint <path>` (add `--checkpoint` to CLI if missing; default = latest under `CHECKPOINT_DIR`).
- Progress: tail `run.log` over SSE; optional heartbeat events every N seconds while process is alive.

### Data
- `GET /api/data/tickers` → `[{ ticker, path, rows?, from?, to? }]`
- `GET /api/data/{ticker}/ohlc?from&to&limit` → `{ candles: [{ time, open, high, low, close, volume }] }`  
  Server-side downsample when `limit` exceeded (e.g. max 5000 points).
- `POST /api/data/upload` — multipart file (`.parquet`, `.csv`) → stored under `data/` with validated ticker name.
- `POST /api/data/fetch` — `{ tickers: string[] }` → trigger existing MOEX loader (async job or sync with timeout); reuse `traider.data`.

### Models / metrics
- `GET /api/models` → checkpoints under `CHECKPOINT_DIR` + linked eval JSON if present
- `GET /api/models/{id}` → meta, config snippet, file sizes, mtime
- `GET /api/models/{id}/metrics` → hit10/hit40, returns, eval summaries from logs/benchmarks when available
- `DELETE /api/models/{id}` → remove checkpoint (+ optional companion files)

### Live (template only)
- `GET /api/live/status` → `{ mode: "template", connected: false, broker: null }`
- `POST /api/live/connect` → `{ ok: false, detail: "LiveBroker not implemented" }` with `501`
- `GET /api/live/positions` → `[]`
- UI shows disabled controls and placeholder panels; no real orders.

## UI pages

| Route | Purpose |
|-------|---------|
| `/train` | Tickers + `training_time` / JSON job editor, Start/Stop, SSE progress, last metrics |
| `/sim` | Checkpoint select, split, Run, equity chart + summary cards |
| `/live` | Template: connection badge, empty positions/orders, disabled trade buttons |
| `/data` | Ticker table, upload, fetch, OHLC lightweight-charts viewer (incl. offline file) |
| `/models` | Checkpoint list, metrics detail, compare two runs (side-by-side numbers), delete |

Shell: responsive app layout — sidebar on desktop, sheet/drawer on mobile. Header: brand, theme toggle (`blue` \| `dark`), job status chip. Icons only via lucide-vue-next.

## Themes

- CSS variables / shadcn semantic tokens.
- `blue`: light background, blue primary.
- `dark`: dark background, same blue primary accent.
- Persist choice in `localStorage`.

## Performance

- One concurrent GPU job (409 on conflict).
- SSE for job progress (no 1s polling).
- OHLC downsample + `limit`; chart data held in `shallowRef` / non-reactive buffer; update chart via imperative API.
- Vue route-level code splitting (`() => import(...)`).
- API reads parquet with column/row filters where possible; avoid loading full history into memory for list endpoints.
- UI container serves static build in compose; Vite HMR only for local `pnpm dev` against `api`.

## Docker Compose (delta)

```yaml
api:
  image: traider:latest
  # no rebuild of traider image
  volumes: same as trainer + ./scripts
  ports: ["8000:8000"]
  entrypoint: ["/app/scripts/api-entrypoint.sh"]
  # installs fastapi uvicorn python-multipart if missing, then uvicorn traider.api.app:app

ui:
  image: node:22-alpine
  working_dir: /app
  volumes: [./apps/web:/app]
  ports: ["5173:5173"]
  command: ["sh", "-c", "npm ci && npm run dev -- --host 0.0.0.0"]
  environment:
    VITE_API_BASE: http://localhost:8000
```

GPU reservation on `api` (same as trainer) so subprocess training can use CUDA.

## Out of scope

- Real LiveBroker / broker OAuth
- Multi-user auth
- Rebuilding or replacing `traider:latest`
- Full TradingView Advanced Chart widget
- Parallel multi-GPU job queue

## Success criteria

1. `docker compose up api ui` works on existing `traider:latest` without `docker build` of traider.
2. From UI: start/stop train, run sim, browse/upload data, view OHLC, list model metrics.
3. Live page is a clear non-functional template.
4. Both themes work; layout usable on phone and desktop.
5. No emoji in UI; icons only.
