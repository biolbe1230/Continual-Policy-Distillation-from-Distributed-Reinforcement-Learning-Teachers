from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import tyro

mp.set_start_method("spawn", force=True)

from metaworld_algorithms.cw_v1.metrics import write_cw_metrics_from_run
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
    # All sequential CW methods use the same finetune curve. The finetune run
    # itself is compared to itself, making its relative FT explicitly zero.
    ft_reference_eval_path = None
    if args.experiment != "independent":
        if args.ft_reference_eval_path is not None:
            ft_reference_eval_path = args.ft_reference_eval_path
        elif args.experiment == "finetune":
            ft_reference_eval_path = (
                args.data_dir.absolute() / run.run_name / "student_eval_meta.json"
            )
        else:
            ft_reference_eval_path = (
                args.data_dir.absolute()
                / "cw10_v1_finetune"
                / "student_eval_meta.json"
            )
    summary_path = write_cw_metrics_from_run(
        args.data_dir.absolute() / run.run_name,
        ft_reference_eval_path=ft_reference_eval_path,
        include_zero_anchor=True,
    )
    print(f"[CW-v1 Test] wrote summary: {summary_path}")


if __name__ == "__main__":
    main()
