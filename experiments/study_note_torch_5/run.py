#!/usr/bin/env python
"""Compatibility entry point for the original NoteTorch experiment command."""
from pathlib import Path
import sys


if __name__ == "__main__":
    experiment_root = Path(__file__).resolve().parent
    sys.path.insert(0, str(experiment_root.parent.parent))
    from traider.models.note.cli import main

    raise SystemExit(main(experiment_root=experiment_root))
else:
    from traider.models.note import training

    sys.modules[__name__] = training
