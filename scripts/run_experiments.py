"""Run the full experiment pipeline.

Usage:
    python scripts/run_experiments.py --config configs/quick.yaml
    python scripts/run_experiments.py --config configs/full.yaml
    python scripts/run_experiments.py --config configs/full.yaml --force oof   # recompute a cached stage
Cached stages (splits, eda, tuning, oof) are reused when their outputs exist.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--force", nargs="*", default=[], help="stages to recompute: splits eda tuning oof")
    args = ap.parse_args()
    run(args.config, tuple(args.force))
