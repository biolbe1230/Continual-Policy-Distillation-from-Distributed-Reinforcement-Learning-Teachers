from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import tyro

mp.set_start_method("spawn", force=True)

from metaworld_algorithms.cw_v1.metrics import write_all_cw_v1_outputs_from_run
from examples.cw_v1.train_cw import Args as TrainArgs
from examples.cw_v1.train_cw import build_run


@dataclass(frozen=True)
class Args(TrainArgs):
    poll_interval: int = 30
    wait_for_training: bool = True
    num_episodes: int = 20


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
    outputs = write_all_cw_v1_outputs_from_run(args.data_dir.absolute() / run.run_name)
    print("[CW-v1 Test] wrote metrics/artifacts:")
    for name, path in sorted(outputs.items()):
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
