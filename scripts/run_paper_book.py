"""Start / cycle the paper book: alpha scores → z_sigma weights → live_trace + journal.

Does not place real orders. Uses offline prices from feature frames by default.
Optional BCS virtual mode if session is already connected.

Docker:
  docker run --rm -v ... traider:latest \\
    /app/.venv/bin/python /app/scripts/run_paper_book.py --once
  docker run --rm -v ... traider:latest \\
    /app/.venv/bin/python /app/scripts/run_paper_book.py --loop --interval 600
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from traider.live.auto import get_auto_engine, resolve_model_path
from traider.rl.features import DEFAULT_TOP10


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _journal_path(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    return root / "paper_journal.jsonl"


def _append_journal(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_cycle(
    *,
    model: str,
    tickers: list[str],
    lookback_days: int,
    cash: float,
    portfolio_cfg: Path,
    journal_dir: Path,
) -> dict[str, Any]:
    eng = get_auto_engine()
    cfg = json.loads(portfolio_cfg.read_text(encoding="utf-8"))
    cfg.pop("note", None)
    model_path = resolve_model_path(model)
    proposal = eng.propose(
        model_path=model_path,
        tickers=tickers,
        lookback_days=lookback_days,
        cash=cash,
        portfolio_cfg=cfg,
    )
    row = {
        "ts": _utc(),
        "model_path": str(model_path),
        "equity": proposal.get("equity"),
        "cash": proposal.get("cash"),
        "n_orders": proposal.get("n_orders"),
        "weights": proposal.get("weights"),
        "engine": proposal.get("engine"),
        "trading_mode": proposal.get("trading_mode"),
        "ok": proposal.get("ok"),
    }
    _append_journal(_journal_path(journal_dir), row)
    # Mirror status for quick dashboards
    status_path = journal_dir / "latest.json"
    status_path.write_text(
        json.dumps({**row, "targets": proposal.get("targets")}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return row


def main() -> None:
    p = argparse.ArgumentParser(description="Paper book runner (no real orders)")
    p.add_argument("--model", default="alpha/alpha_v2.joblib")
    p.add_argument("--tickers", default=",".join(DEFAULT_TOP10))
    p.add_argument("--lookback-days", type=int, default=400)
    p.add_argument("--cash", type=float, default=1_000_000.0)
    p.add_argument("--portfolio-cfg", default="configs/portfolio_paper.json")
    p.add_argument("--journal-dir", default="logs/paper_book")
    p.add_argument("--once", action="store_true", help="Single propose cycle")
    p.add_argument("--loop", action="store_true", help="Repeat until killed")
    p.add_argument("--interval", type=int, default=600, help="Seconds between cycles")
    p.add_argument("--cycles", type=int, default=0, help="Stop after N cycles (0=∞)")
    args = p.parse_args()

    tickers = [t.strip().upper() for t in str(args.tickers).split(",") if t.strip()]
    cfg_path = Path(args.portfolio_cfg)
    journal = Path(args.journal_dir)
    if not cfg_path.exists():
        raise SystemExit(f"missing portfolio cfg: {cfg_path}")

    mode = "once" if args.once or not args.loop else "loop"
    print(
        json.dumps(
            {
                "event": "paper_start",
                "mode": mode,
                "model": args.model,
                "tickers": tickers,
                "cfg": str(cfg_path),
                "at": _utc(),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    n = 0
    while True:
        n += 1
        try:
            row = run_cycle(
                model=args.model,
                tickers=tickers,
                lookback_days=args.lookback_days,
                cash=args.cash,
                portfolio_cfg=cfg_path,
                journal_dir=journal,
            )
            print(json.dumps({"event": "cycle", "n": n, **row}, ensure_ascii=False), flush=True)
        except Exception as e:
            print(
                json.dumps({"event": "cycle_error", "n": n, "error": str(e), "at": _utc()}),
                flush=True,
            )
            if mode == "once":
                raise
        if mode == "once":
            break
        if args.cycles > 0 and n >= args.cycles:
            break
        time.sleep(max(30, int(args.interval)))


if __name__ == "__main__":
    main()
