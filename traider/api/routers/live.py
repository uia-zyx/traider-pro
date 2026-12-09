from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from traider.api.deps import checkpoint_dir
from traider.api.schemas import LiveStatus
from traider.broker.bcs import BcsError, get_live_session

router = APIRouter(prefix="/live", tags=["live"])


def _paper_trace_path() -> Path:
    return checkpoint_dir() / "live_trace.json"


class ConnectBody(BaseModel):
    token: str | None = Field(default=None, description="BCS refresh-token")
    trading_mode: Literal["virtual", "real"] = "virtual"
    virtual_cash: float = Field(default=1_000_000.0, gt=0)
    watch_tickers: list[str] | None = None


class SubscribeBody(BaseModel):
    tickers: list[str]
    class_code: str = "TQBR"
    depth: int = Field(default=20, ge=1, le=20)


class OrderBody(BaseModel):
    ticker: str
    side: Literal["buy", "sell"]
    quantity: int = Field(ge=1)
    order_type: Literal["market", "limit"] = "market"
    price: float | None = None
    class_code: str = "TQBR"
    stop_loss: float | None = Field(default=None, gt=0)
    take_profit: float | None = Field(default=None, gt=0)
    leverage: float | None = Field(default=None, ge=1, le=50)


class CloseBody(BaseModel):
    ticker: str
    quantity: int | None = Field(default=None, ge=1)
    price: float | None = None


class ResetVirtualBody(BaseModel):
    cash: float | None = Field(default=None, gt=0)


@router.get("/status", response_model=LiveStatus)
def live_status() -> LiveStatus:
    sess = get_live_session()
    st = sess.status()
    return LiveStatus(
        mode=st["mode"],  # type: ignore[arg-type]
        trading_mode=st.get("trading_mode"),
        connected=bool(st["connected"]),
        broker=st.get("broker"),
        paper_available=bool(st.get("paper_available")),
        detail=st.get("detail"),
        token_configured=bool(st.get("token_configured")),
        ws_connected=bool(st.get("ws_connected")),
        watch_tickers=list(st.get("watch_tickers") or []),
        portfolio=st.get("portfolio") if isinstance(st.get("portfolio"), dict) else None,
        cash=st.get("cash"),
        equity=st.get("equity"),
        virtual=st.get("virtual") if st.get("trading_mode") == "virtual" else None,
        margin=st.get("margin"),
    )


@router.post("/connect")
def live_connect(body: ConnectBody | None = None) -> dict[str, Any]:
    sess = get_live_session()
    body = body or ConnectBody()
    try:
        return sess.connect(
            refresh_token=body.token,
            trading_mode=body.trading_mode,
            virtual_cash=body.virtual_cash,
            watch_tickers=body.watch_tickers,
        )
    except BcsError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"BCS: {e}") from e


@router.post("/disconnect")
def live_disconnect() -> dict[str, Any]:
    return get_live_session().disconnect()


@router.get("/positions")
def live_positions() -> list:
    sess = get_live_session()
    if sess.connected:
        try:
            return sess.positions()
        except Exception:
            pass
    path = _paper_trace_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    tickers = data.get("tickers") or []
    weights = data.get("weights_final") or []
    if not weights and data.get("weights"):
        wrows = data["weights"]
        weights = wrows[-1] if wrows else []
    out = []
    for i, t in enumerate(tickers):
        w = float(weights[i]) if i < len(weights) else 0.0
        if abs(w) < 1e-6:
            continue
        out.append(
            {
                "ticker": t,
                "weight": round(w, 4),
                "side": "long" if w > 0 else "flat",
                "source": "paper",
            }
        )
    return out


@router.get("/portfolio")
def live_portfolio(force: bool = False) -> dict:
    sess = get_live_session()
    if not sess.connected:
        raise HTTPException(status_code=400, detail="не подключено")
    try:
        return sess.refresh_portfolio(force=bool(force))
    except BcsError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/subscribe")
def live_subscribe(body: SubscribeBody) -> dict:
    sess = get_live_session()
    try:
        return sess.subscribe_order_book(
            body.tickers, class_code=body.class_code, depth=body.depth
        )
    except BcsError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.get("/orderbook")
def live_orderbook() -> dict:
    return get_live_session().order_books()


@router.post("/orders")
def live_place_order(body: OrderBody) -> dict:
    sess = get_live_session()
    try:
        return sess.place_order(
            ticker=body.ticker,
            side=body.side,
            quantity=body.quantity,
            order_type=body.order_type,
            price=body.price,
            class_code=body.class_code,
            stop_loss=body.stop_loss,
            take_profit=body.take_profit,
            leverage=body.leverage,
        )
    except (BcsError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.get("/orders")
def live_orders() -> list:
    return get_live_session().last_orders


@router.post("/close")
def live_close_position(body: CloseBody) -> dict:
    sess = get_live_session()
    try:
        return sess.close_position(body.ticker, quantity=body.quantity, price=body.price)
    except (BcsError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/virtual/reset")
def live_reset_virtual(body: ResetVirtualBody | None = None) -> dict:
    sess = get_live_session()
    body = body or ResetVirtualBody()
    try:
        return sess.reset_virtual(body.cash)
    except BcsError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.get("/paper-trace")
def paper_trace() -> dict:
    path = _paper_trace_path()
    if not path.exists():
        return {"ok": False, "detail": "нет paper-снимка — запустите обучение или симуляцию"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["ok"] = True
        data["path"] = str(path)
        return data
    except Exception as e:
        return {"ok": False, "detail": str(e)}


@router.get("/margin")
def live_margin(tickers: str | None = None) -> dict:
    """Снимок маржинальных дисконтов BCS (discountLong → implied leverage)."""
    sess = get_live_session()
    tlist = None
    if tickers:
        tlist = [x.strip().upper() for x in tickers.split(",") if x.strip()]
    elif sess.watch_tickers:
        tlist = list(sess.watch_tickers)
    try:
        if sess.client.configured:
            sess.refresh_discounts(force=False)
    except BcsError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"BCS discounts: {e}") from e
    return sess.margin_snapshot(tickers=tlist)


@router.get("/discounts")
def live_discounts() -> dict:
    """Полная карта ticker → discountLong."""
    sess = get_live_session()
    try:
        disc = sess.refresh_discounts(force=False)
    except BcsError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"BCS discounts: {e}") from e
    return {
        "n": len(disc),
        "updated_at": sess._discounts_at or None,
        "discounts": disc,
        "note": "discountLong: доля нотионала как ГО. Плечо ≈ 1/discount.",
    }


@router.post("/discounts/refresh")
def live_discounts_refresh() -> dict:
    sess = get_live_session()
    if not sess.client.configured:
        raise HTTPException(status_code=400, detail="BCS токен не задан")
    try:
        disc = sess.refresh_discounts(force=True)
    except BcsError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"BCS discounts: {e}") from e
    return {
        "ok": True,
        "n": len(disc),
        "updated_at": sess._discounts_at or None,
        "margin": sess.margin_snapshot(tickers=sess.watch_tickers or None),
    }


@router.get("/universe")
def live_universe(
    q: str | None = None,
    limit: int = 5000,
    force: bool = False,
) -> dict:
    """Каталог акций: MOEX TQBR ∪ BCS discounts.

    По умолчанию force=False — память/диск-кэш (быстро).
    force=True — обновить с ISS/BCS (кнопка «Обновить»).
    """
    from concurrent.futures import ThreadPoolExecutor

    from traider.data.moex import fetch_tqbr_board_ref

    limit = max(20, min(int(limit), 10000))
    sess = get_live_session()
    force_b = bool(force)

    def _board() -> list:
        return fetch_tqbr_board_ref(force=force_b)

    def _disc() -> tuple[dict[str, float], str | None]:
        try:
            if sess.connected or sess.client.configured:
                return sess.refresh_discounts(force=force_b), None
            return {}, "bcs token not configured"
        except Exception as e:
            return {}, str(e)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_board = pool.submit(_board)
            f_disc = pool.submit(_disc)
            board = f_board.result(timeout=25)
            try:
                # BCS не должен держать каталог: при зависании отдаём только MOEX
                disc, bcs_err = f_disc.result(timeout=4 if not force_b else 12)
            except Exception as e:
                disc, bcs_err = {}, f"bcs timeout/skip: {e}"
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"universe MOEX: {e}") from e

    by_t: dict[str, dict[str, Any]] = {}
    for row in board:
        t = str(row.get("ticker") or "").upper()
        if not t:
            continue
        price = row.get("last") if row.get("last") is not None else row.get("prev")
        lot = max(1, int(row.get("lot") or 1))
        try:
            px = float(price) if price is not None else None
        except (TypeError, ValueError):
            px = None
        by_t[t] = {
            "ticker": t,
            "name": str(row.get("name") or t),
            "lot": lot,
            "price": px,
            "lot_cost": round(px * lot, 2) if px is not None else None,
            "discount": disc.get(t),
            "bcs": t in disc,
            "source": "moex_iss",
        }

    for t, d in disc.items():
        key = str(t).upper()
        if key in by_t:
            by_t[key]["discount"] = d
            by_t[key]["bcs"] = True
            by_t[key]["source"] = "moex_iss+bcs"
            continue
        by_t[key] = {
            "ticker": key,
            "name": key,
            "lot": 1,
            "price": None,
            "lot_cost": None,
            "discount": d,
            "bcs": True,
            "source": "bcs",
        }

    query = (q or "").strip().upper()
    items = list(by_t.values())
    if query:
        items = [
            r
            for r in items
            if query in str(r.get("ticker") or "")
            or query in str(r.get("name") or "").upper()
        ]
    items.sort(key=lambda r: (0 if r.get("bcs") else 1, str(r.get("ticker") or "")))
    rows = items[:limit]
    return {
        "n": len(rows),
        "total": len(by_t),
        "board_n": len(board),
        "bcs_n": len(disc),
        "q": q or "",
        "force": bool(force),
        "sources": {
            "tqbr": "moex_iss",
            "bcs": "instruments-discounts" if disc else (bcs_err or "empty"),
        },
        "instruments": rows,
    }


@router.get("/buyable")
def live_buyable(
    cash: float | None = None,
    tickers: str | None = None,
    limit: int = 80,
) -> dict:
    """Автофильтр акций: price×lot ≤ свободный кэш (лот/цены из BCS)."""
    sess = get_live_session()
    tlist = None
    if tickers:
        tlist = [x.strip().upper() for x in tickers.split(",") if x.strip()]
    try:
        return sess.buyable(
            cash=cash,
            tickers=tlist,
            limit=max(1, min(int(limit), 300)),
        )
    except BcsError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"buyable: {e}") from e


# ----- Auto Live: trained alpha → weights → orders -----


class AutoScoreBody(BaseModel):
    model: str | None = None
    tickers: list[str] | None = None
    lookback_days: int = Field(default=400, ge=60, le=2000)
    series_ticker: str | None = None
    series_limit: int = Field(default=800, ge=50, le=12000)
    signal: str | None = Field(
        default=None,
        description="alpha",
    )


class AutoPortfolioOptions(BaseModel):
    model_id: str | None = Field(default=None, min_length=1, max_length=240)
    weight_mode: str | None = None
    topk: int | None = Field(default=None, ge=1, le=15)
    use_meta_size: bool | None = None
    rebalance_every: int | None = Field(default=None, ge=1, le=200)

    def portfolio_overrides(self) -> dict[str, Any]:
        config: dict[str, Any] = self.model_dump(
            include={"weight_mode", "use_meta_size", "rebalance_every"}, exclude_none=True
        )
        if self.topk is not None:
            config.update(topk_long=self.topk, topk_short=self.topk)
        return config


class AutoProposeBody(AutoPortfolioOptions):
    model: str | None = None
    tickers: list[str] | None = None
    lookback_days: int = Field(default=400, ge=60, le=2000)
    cash: float | None = Field(default=None, ge=0)
    signal: str | None = None
    auto_leverage: bool | None = None
    leverage: float | None = Field(default=None, ge=1, le=50)


class AutoExecuteBody(BaseModel):
    dry_run: bool = True
    allow_real: bool = False
    orders: list[dict[str, Any]] | None = None


class AutoStartBody(AutoPortfolioOptions):
    model: str | None = None
    tickers: list[str] | None = None
    lookback_days: int = Field(default=400, ge=60, le=2000)
    interval_sec: int = Field(default=60, ge=15, le=3600)
    dry_run: bool = True
    allow_real: bool = False
    signal: str | None = None
    auto_leverage: bool = False
    leverage: float | None = Field(default=None, ge=1, le=50)


class AutoSimulateBody(AutoPortfolioOptions):
    date_from: str = Field(..., description="YYYY-MM-DD")
    date_to: str = Field(..., description="YYYY-MM-DD inclusive")
    model: str | None = None
    tickers: list[str] | None = None
    lookback_days: int = Field(default=400, ge=60, le=2000)
    signal: str | None = None
    cash: float = Field(default=1_000_000.0, ge=10_000, le=1e9)
    auto_leverage: bool = False
    leverage: float | None = Field(default=None, ge=1, le=50)


def _auto_model(body: AutoProposeBody | AutoStartBody | AutoSimulateBody, *, real: bool = False) -> tuple[str | None, str | None]:
    if body.model_id is None:
        return body.model, body.signal
    if body.model is not None or body.signal not in (None, "alpha"):
        raise HTTPException(status_code=422, detail="Выберите одну модель из каталога")
    from traider.api.model_catalog import resolve_catalog_model

    _, path = resolve_catalog_model(body.model_id, "real_auto" if real else "auto")
    return str(path), "alpha"


@router.get("/auto/status")
def auto_status() -> dict:
    from traider.api.model_catalog import alpha_model_id
    from traider.live.auto import get_auto_engine

    status = get_auto_engine().status()
    sess = get_live_session()
    return {
        **status,
        "model_id": alpha_model_id(status.get("model_path")) if status.get("signal") == "alpha" else None,
        "session": {
            "connected": sess.connected,
            "trading_mode": sess.trading_mode,
        },
    }


@router.post("/auto/start")
def auto_start(body: AutoStartBody | None = None) -> dict:
    from traider.live.auto import get_auto_engine

    body = body or AutoStartBody()
    model, signal = _auto_model(body, real=body.allow_real and not body.dry_run)
    try:
        return get_auto_engine().start(
            model_path=model,
            tickers=body.tickers,
            lookback_days=body.lookback_days,
            interval_sec=body.interval_sec,
            dry_run=body.dry_run,
            allow_real=body.allow_real,
            signal=signal,
            auto_leverage=body.auto_leverage,
            leverage=body.leverage,
            portfolio_cfg=body.portfolio_overrides(),
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except BcsError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/auto/stop")
def auto_stop() -> dict:
    from traider.live.auto import get_auto_engine

    return get_auto_engine().stop()


@router.post("/auto/run-once")
def auto_run_once(body: AutoStartBody | None = None) -> dict:
    """Один цикл propose→execute без фонового потока."""
    from traider.live.auto import get_auto_engine, resolve_model_path

    body = body or AutoStartBody()
    model, signal = _auto_model(body, real=body.allow_real and not body.dry_run)
    eng = get_auto_engine()
    try:
        if str(signal or "").strip().lower() in {"note", "note_torch", "rl_note"}:
            return eng.run_once(signal=signal)
        if model:
            try:
                eng.model_path = resolve_model_path(model)
            except FileNotFoundError:
                if (signal or "alpha") == "alpha":
                    raise
        if body.tickers:
            eng.tickers = [t.upper() for t in body.tickers]
        if signal:
            eng.signal = signal
        eng.lookback_days = body.lookback_days
        eng.auto_dry_run = body.dry_run
        eng.auto_allow_real = body.allow_real and not body.dry_run
        eng.auto_leverage = bool(body.auto_leverage)
        eng.fixed_leverage = (
            float(body.leverage)
            if body.leverage is not None and not body.auto_leverage
            else None
        )
        return eng.run_once(
            dry_run=body.dry_run,
            allow_real=body.allow_real and not body.dry_run,
            model_path=model,
            signal=signal,
            tickers=body.tickers,
            portfolio_cfg=body.portfolio_overrides(),
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except BcsError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/auto/score")
def auto_score(body: AutoScoreBody | None = None) -> dict:
    from traider.live.auto import get_auto_engine

    body = body or AutoScoreBody()
    try:
        return get_auto_engine().score(
            model_path=body.model,
            tickers=body.tickers,
            lookback_days=body.lookback_days,
            series_ticker=body.series_ticker,
            series_limit=body.series_limit,
            signal=body.signal,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/auto/propose")
def auto_propose(body: AutoProposeBody | None = None) -> dict:
    from traider.live.auto import get_auto_engine

    body = body or AutoProposeBody()
    model, signal = _auto_model(body)
    try:
        overrides = body.portfolio_overrides()
        return get_auto_engine().propose(
            model_path=model,
            tickers=body.tickers,
            lookback_days=body.lookback_days,
            cash=body.cash,
            signal=signal,
            portfolio_cfg=overrides or None,
            auto_leverage=body.auto_leverage,
            leverage=body.leverage,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/auto/execute")
def auto_execute(body: AutoExecuteBody | None = None) -> dict:
    from traider.live.auto import get_auto_engine

    body = body or AutoExecuteBody()
    try:
        return get_auto_engine().execute(
            orders=body.orders,
            dry_run=body.dry_run,
            allow_real=body.allow_real,
        )
    except BcsError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.post("/auto/simulate")
def auto_simulate(body: AutoSimulateBody) -> dict:
    """Офлайн-симуляция авто: даты → сделки модели + equity (logs/sims/auto_sim_*)."""
    from traider.live.auto_sim import simulate_auto

    model, signal = _auto_model(body)
    overrides = body.portfolio_overrides()
    if body.auto_leverage:
        overrides["auto_leverage"] = True
    elif body.leverage is not None:
        overrides["leverage"] = float(body.leverage)
    try:
        return simulate_auto(
            date_from=body.date_from,
            date_to=body.date_to,
            signal=signal,
            tickers=body.tickers,
            model=model,
            lookback_days=body.lookback_days,
            initial_cash=body.cash,
            portfolio_cfg=overrides or None,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
