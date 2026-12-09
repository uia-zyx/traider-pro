# LLM advisor implementation plan

> **For Claude:** implement task-by-task; mark checkboxes.

**Goal:** OpenAI-compatible LLM assess (news+ticker) with advisor/trade modes on ≥30m.

## Tasks

### 1. Backend LLM module + router
- Create `traider/llm/` client, news RSS, assess
- Router `/api/llm/status`, `/api/llm/assess`
- Support interval 30 via resample from 10m
- Tests with mocked HTTP

### 2. Live UI
- Tab LLM, mode advisor/trade
- TF 30м button; gate assess on ≥30
- Sim debounce assess; trade mode fills side

### 3. Verify
- pytest + web build + smoke assess
