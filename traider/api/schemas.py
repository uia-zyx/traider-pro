from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

JobType = Literal[
    "train_alpha",
    "train_alpha_rank",
    "nested_wf_rank",
    "policy_benchmark",
    "backtest_alpha",
    "build_features",
    "screen_universe",
    "screen_speculate",
    "train_rl",
    "train_rl_sweep",
    "backtest_rl",
    "train_note_torch",
    "train_sdk",
]


class CreateJobRequest(BaseModel):
    type: JobType
    config: dict[str, Any] = Field(default_factory=dict)


class JobOut(BaseModel):
    id: str
    type: str
    status: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    pid: int | None = None
    exit_code: int | None = None
    error: str | None = None
    log_path: str | None = None
    result_path: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)


class FetchDataRequest(BaseModel):
    tickers: list[str]
    lookback_days: int = 400
    interval: int = 10
    source: Literal["moex", "bcs"] = "moex"
    class_code: str = "TQBR"


class LiveStatus(BaseModel):
    mode: Literal["template", "paper", "virtual", "real", "bcs"] = "template"
    trading_mode: Literal["offline", "virtual", "real"] | None = None
    connected: bool = False
    broker: str | None = None
    paper_available: bool = False
    detail: str | None = None
    token_configured: bool = False
    ws_connected: bool = False
    watch_tickers: list[str] = Field(default_factory=list)
    portfolio: dict[str, Any] | None = None
    cash: float | None = None
    equity: float | None = None
    virtual: dict[str, Any] | None = None
    margin: dict[str, Any] | None = None
