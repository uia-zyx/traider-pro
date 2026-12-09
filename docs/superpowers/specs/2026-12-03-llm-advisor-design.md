# LLM advisor + trade modes — 2026-12-03

## Goal

OpenAI-compatible LLM assesses **news + ticker context** and returns a trade signal.
Two UI modes: **advisor** (comment only) and **trade** (can fill order side).
LLM runs on bars **≥ 30 minutes** (resample from 10m when needed).

## Provider

Env (OpenAI-compatible for Ollama **and** cloud free tiers):

- `LLM_BASE_URL` (default `http://host.docker.internal:11434/v1`)
- `LLM_API_KEY` (default `ollama` / empty-ok for local)
- `LLM_MODEL` (default `llama3.2`)
- `LLM_TIMEOUT_SEC` (default `45`)

If unreachable → structured heuristic from RSS titles (still returns side/summary).

## API

`POST /api/llm/assess`

```json
{
  "ticker": "SBER",
  "interval": 30,
  "price": 280.5,
  "alpha_score": 0.58,
  "bar_time": 1796137200,
  "mode": "advisor"
}
```

Response:

```json
{
  "ok": true,
  "side": "BUY|HOLD|SELL",
  "confidence": 0.0,
  "summary": "...",
  "points": ["..."],
  "risks": ["..."],
  "news": [{"title": "...", "source": "...", "url": "...", "published": "..."}],
  "provider": "openai-compat|heuristic",
  "model": "...",
  "interval": 30
}
```

`GET /api/llm/status` → configured base_url/model + ping ok/fail.

## News

Free RSS only (no paid APIs): Google News RSS query by ticker/name + optional MOEX-related feeds.
Titles/snippets fed into the LLM prompt (capped).

## UI (Live / Trade)

- Chart tabs: **Свечи | Обучение | LLM**
- Mode toggle: **Советник | Торговля**
- LLM assess requires chart TF ≥ 30м (buttons: 30м / 1ч / 4ч / 1д…). Below → hint to switch TF.
- Simulation: on bar change (debounce), call assess with cursor price + alpha score; show card next to alpha advice.
- Trade mode: «В заявку» sets side from LLM (confirm still required for real).

## Non-goals

- LLM does not replace rank-alpha training.
- No auto real orders without existing confirm flow.
