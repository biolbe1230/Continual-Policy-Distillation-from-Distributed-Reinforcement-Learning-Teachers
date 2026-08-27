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

from examples.cw_v1.train_cw import Args as TrainArgs
from examples.cw_v1.train_cw import build_run


@dataclass(frozen=True)
class Args(TrainArgs):
    """CW20 training defaults: external evaluation and ten saved points/stage."""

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
    run.start()


if __name__ == "__main__":
    main()
