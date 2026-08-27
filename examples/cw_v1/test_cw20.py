from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import tyro

SUPERLONGCPD_DIR = Path(
    os.environ.get("SUPERLONGCPD_DIR", "/export/pgs/heqijun/SuperLongCPD")
)
if str(SUPERLONGCPD_DIR) not in sys.path:
    sys.path.insert(0, str(SUPERLONGCPD_DIR))

from examples.cw_v1.test_cw import Args as TestArgs
from examples.cw_v1.train_cw import build_run
from metaworld_algorithms.cw_v1.metrics import write_cw_metrics_from_run


@dataclass(frozen=True)
class Args(TestArgs):
    """CW20 external watcher with finetune as the common FT reference."""

    benchmark: Literal["cw20"] = "cw20"
    eval_frequency: int = 0
    num_stage_checkpoints: int = 10


def main() -> None:
    args = tyro.cli(Args)
    run = build_run(args)
    if args.track:
        assert args.wandb_project is not None and args.wandb_entity is not None
        run.enable_wandb(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=run,
            resume="allow",
        )
    run.test(
        num_episodes=args.num_episodes,
        poll_interval=args.poll_interval,
        wait_for_training=args.wait_for_training,
    )
    # All sequential CW20 methods share one finetune reference. Evaluating the
    # finetune run against itself makes its relative FT explicitly zero.
    reference_path = None
    if args.experiment != "independent":
        if args.ft_reference_eval_path is not None:
            reference_path = args.ft_reference_eval_path
        elif args.experiment == "finetune":
            reference_path = (
                args.data_dir.absolute() / run.run_name / "student_eval_meta.json"
            )
        else:
            reference_path = (
                args.data_dir.absolute()
                / "cw20_v1_finetune"
                / "student_eval_meta.json"
            )
    summary_path = write_cw_metrics_from_run(
        args.data_dir.absolute() / run.run_name,
        ft_reference_eval_path=reference_path,
        include_zero_anchor=True,
    )
    print(f"[CW20 Test] wrote summary: {summary_path}")


if __name__ == "__main__":
    main()
