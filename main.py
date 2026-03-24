from __future__ import annotations

import argparse
import json
from pathlib import Path

from adaptive_trading import PipelineConfig, TradingResearchPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train harmonic + non-harmonic detectors and an RL policy on historical XAUUSD data.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Repository root containing the data directory.",
    )
    parser.add_argument(
        "--max-master-rows",
        type=int,
        default=None,
        help="Optional cap on the master timeframe rows for faster iteration.",
    )
    parser.add_argument(
        "--nn-max-samples",
        type=int,
        default=None,
        help="Optional cap on neural-network training samples.",
    )
    parser.add_argument(
        "--nn-epochs",
        type=int,
        default=None,
        help="Override the neural-network epoch count.",
    )
    parser.add_argument(
        "--rl-epochs",
        type=int,
        default=None,
        help="Override the RL policy epoch count.",
    )
    parser.add_argument(
        "--hold-bars",
        type=int,
        default=None,
        help="Override the maximum bars a trade may stay open during backtests.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = PipelineConfig()

    if args.max_master_rows is not None:
        config.data.max_master_rows = args.max_master_rows
    if args.nn_max_samples is not None:
        config.neural.max_training_samples = args.nn_max_samples
    if args.nn_epochs is not None:
        config.neural.epochs = args.nn_epochs
    if args.rl_epochs is not None:
        config.rl.epochs = args.rl_epochs
    if args.hold_bars is not None:
        config.backtest.max_hold_bars = args.hold_bars

    pipeline = TradingResearchPipeline(repo_root=args.repo_root, config=config)
    metrics = pipeline.run()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
