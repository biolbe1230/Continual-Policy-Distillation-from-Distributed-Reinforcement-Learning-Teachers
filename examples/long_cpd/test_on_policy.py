"""Evaluate checkpoints produced by examples/long_cpd/train_on_policy.py."""
# ruff: noqa: E402

import multiprocessing as mp

mp.set_start_method("spawn", force=True)

from dataclasses import dataclass
from pathlib import Path

import tyro

from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.train_student_opd import OnPolicyDistillationRun
from metaworld_algorithms.rl.algorithms import CPDDAggerConfig, WorkerPPOConfig

try:
    from examples.long_cpd.teachers_config import worker_configs
    from examples.long_cpd.train_on_policy import (
        BATCH_SIZE,
        CKPT_INTERVAL,
        LOG_FREQUENCY,
        NUM_STEPS,
        _central_config,
    )
except ModuleNotFoundError:
    from teachers_config import worker_configs
    from train_on_policy import (
        BATCH_SIZE,
        CKPT_INTERVAL,
        LOG_FREQUENCY,
        NUM_STEPS,
        _central_config,
    )


@dataclass(frozen=True)
class Args:
    seed: int = 42
    run_name: str = "mt40_opd"
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    data_dir: Path = Path("./run_results")
    teacher_dir: Path = Path("/data/models/hqj/metaworld/teachers")
    num_episodes: int | None = None
    poll_interval: int = 30
    wait_for_training: bool = True


def main() -> None:
    args = tyro.cli(Args)
    run = OnPolicyDistillationRun(
        run_name=args.run_name,
        seed=args.seed,
        data_dir=args.data_dir,
        teacher_dir=args.teacher_dir,
        env=MetaworldConfig(
            env_id="MT50",
            terminate_on_success=True,
            use_one_hot=False,
        ),
        central_algorithm_config=_central_config(data_parallel_devices=1),
        test_worker_config=WorkerPPOConfig(num_tasks=1),
        teacher_configs=worker_configs,
        distill_batch_size=BATCH_SIZE,
        log_frequency=LOG_FREQUENCY,
        save_frequency=CKPT_INTERVAL,
        num_steps=NUM_STEPS,
        max_collect_devices=4,
        collect_workers_per_device=20,
        resume=False,
        resume_stage=None,
    )

    if args.track:
        if args.wandb_project is None or args.wandb_entity is None:
            raise ValueError("--wandb-project and --wandb-entity are required")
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


if __name__ == "__main__":
    main()
