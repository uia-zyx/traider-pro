"""Read-only public market data."""
from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query

from traider.api.deps import data_dir
from traider.markets.providers import (
    PROVIDERS, MarketProviderError, MarketSymbolNotFound, get_candles,
)

router = APIRouter(prefix="/markets", tags=["markets"])


@router.get("/providers")
def market_providers() -> dict:
    return {"providers": [{"id": key, **provider} for key, provider in PROVIDERS.items()]}


@router.get("/candles")
def market_candles(
    provider: Literal["moex", "binance", "kraken"],
    symbol: Annotated[str, Query(pattern=r"^[a-zA-Z0-9._-]{1,24}$")],
    interval: str = "1h",
    limit: Annotated[int, Query(ge=2, le=500)] = 200,
) -> dict:
    if interval not in PROVIDERS[provider]["intervals"]:
        raise HTTPException(status_code=422, detail="Провайдер не поддерживает этот таймфрейм")
    symbol = symbol.upper()
    try:
        result = get_candles(provider, symbol, interval, limit, data_dir=data_dir())
    except MarketSymbolNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except MarketProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"provider": provider, "symbol": symbol, "interval": interval,
            "source": result.source, "candles": result.candles}
