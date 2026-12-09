"""Run the historical top10/top30 presets through the current walk-forward evaluator."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from traider.alpha.nested_wf_rank import run_nested_wf_rank
from traider.rl.features import DEFAULT_TOP10, DEFAULT_TOP30


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="logs/nested_wf_rank/latest.json")
    p.add_argument("--max-folds", type=int, default=None)
    p.add_argument("--lookback-days", type=int, default=1500)
    p.add_argument("--train-months", type=int, default=12)
    p.add_argument("--val-months", type=int, default=2)
    p.add_argument("--test-months", type=int, default=1)
    p.add_argument("--holdout-months", type=int, default=6)
    p.add_argument("--exclude-holdout-from", help="Use a fixed final cutoff for reproducing an earlier run")
    p.add_argument("--horizons", default="54")
    p.add_argument("--universe", choices=("top10", "top30"), default="top10")
    p.add_argument("--meta", action="store_true", help="Enable meta-label sizing (off by default)")
    p.add_argument("--no-meta", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--weight-eps", type=float, default=0.12)
    p.add_argument("--min-cs-score-std", type=float, default=0.0)
    p.add_argument("--no-vol-scale", action="store_true")
    args = p.parse_args()

    hs = tuple(int(x) for x in str(args.horizons).split(",") if x.strip())
    use_meta = bool(args.meta) and not bool(args.no_meta)
    tickers = list(DEFAULT_TOP30 if args.universe == "top30" else DEFAULT_TOP10)
    result = run_nested_wf_rank(
        tickers,
        Path(args.data_dir),
        lookback_days=args.lookback_days,
        train_months=args.train_months,
        val_months=args.val_months,
        test_months=args.test_months,
        horizons=hs,
        use_meta=use_meta,
        weight_eps=args.weight_eps,
        min_cs_score_std=args.min_cs_score_std,
        vol_scale_labels=not args.no_vol_scale,
        max_folds=args.max_folds,
        holdout_months=args.holdout_months,
        exclude_holdout_from=args.exclude_holdout_from,
    )
    result["created_at"] = datetime.now(timezone.utc).isoformat()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {k: result[k] for k in result if k != "folds"}
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if result["n_valid_folds"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
