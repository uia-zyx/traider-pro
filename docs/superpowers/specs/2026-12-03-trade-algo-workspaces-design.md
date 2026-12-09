# Trade algorithm workspaces

## Goal

After choosing virtual/real account, Trade opens two purpose-built workspaces — **Model** (trained α/RL) and **LLM** (news assess) — instead of one mixed Live terminal.

## Flow

1. **Account** — virtual | real BCS → Connect  
2. **Algorithm** — cards: Model | LLM (Auto stays available under Model)  
3. **Workspace** — `LiveView` with `algo` + `embedded`; header can switch algorithm without disconnect

## Model workspace

- Panes: candles, train WF; simulation on 10m train candles; alpha score → ticket  
- No LLM pane / LLM ticket block  
- Model select + «Сигнал модели» / Auto in Trade chrome

## LLM workspace

- Panes: candles (≥30m), LLM assess (advisor | trade)  
- No train WF / sim-first tools; model-score card hidden  
- Assess uses news + optional alpha as context only

## LiveView props

- `algo: 'model' | 'llm' | 'all'` (default `all` for legacy)  
- `embedded: boolean` — shrink session chrome when Trade owns connect
