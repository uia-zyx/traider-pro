"""Run an installed training algorithm in a separate process."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from traider.logutil import setup_logging
from traider.sdk import TrainingContext
from traider.sdk.application import application_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m traider.sdk")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    run = commands.add_parser("run")
    run.add_argument("algorithm_id")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--data-dir", type=Path, default=Path("data"))
    run.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    run.add_argument("--artifact-dir", type=Path, required=True)
    args = parser.parse_args()
    setup_logging()
    try:
        pipeline = application_pipeline()
        if args.command == "list":
            print(json.dumps({"algorithms": pipeline.catalog()}, ensure_ascii=False))
            return 0
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Training configuration must be a JSON object")
        context = TrainingContext(
            config=config, data_dir=args.data_dir,
            checkpoint_dir=args.checkpoint_dir, artifact_dir=args.artifact_dir,
        )
        result = pipeline.run(args.algorithm_id, context)
        report = context.artifact_dir / "sdk-result.json"
        temporary = report.with_suffix(".tmp")
        temporary.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(report)
        print(json.dumps({"ok": result.ok, "training_algorithm": result.algorithm_id}, ensure_ascii=False), flush=True)
        return 0 if result.ok else 1
    except Exception as exc:
        # Keep a structured terminal line for the job runner as well as a nonzero exit.
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
