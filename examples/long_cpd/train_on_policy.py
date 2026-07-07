"""Train a context-1 MoE student with continual DAgger distillation."""
# ruff: noqa: E402

import multiprocessing as mp

# AsyncVectorEnv workers must not fork a process after JAX initializes CUDA.
mp.set_start_method("spawn", force=True)

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import tyro

from metaworld_algorithms.config.networks import SeqTransformerPolicyConfig
from metaworld_algorithms.config.nn import SwitchTransformerBlockConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import CPDDAggerConfig
from metaworld_algorithms.rl.algorithms.cpd_dagger import (
    CPDDAggerTrainingConfig,
)
from metaworld_algorithms.train_student_dagger import Run

try:
    from examples.long_cpd.teachers_config import worker_configs
except ModuleNotFoundError:
    from teachers_config import worker_configs


@dataclass(frozen=True)
class Args:
    seed: int = 42
    run_name: str = "mt45_cpd_dagger_moe"
    data_dir: Path = Path("./run_results")
    teacher_dir: Path = Path("/data/models/hqj/metaworld/teachers")
    loss_type: Literal["mse", "kl", "reverse_kl"] = "mse"
    use_task_one_hot: bool = False
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None


def main() -> None:
    args = tyro.cli(Args)
    run = Run(
        run_name=args.run_name,
        seed=args.seed,
        data_dir=args.data_dir,
        teacher_dir=args.teacher_dir,
        env=MetaworldConfig(
            env_id="MT50",
            terminate_on_success=False,
            use_one_hot=False,
        ),
        algorithm_config=CPDDAggerConfig(
            num_tasks=1,
            gamma=0.99,
            learning_rate=1e-5,
            max_grad_norm=1.0,
            loss_type=args.loss_type,
            num_epochs=3,
            min_std=1e-4,
            aux_loss_coefficient=1e-3,
            hidden_size=256,
            sequence_length=1,
            use_task_one_hot=args.use_task_one_hot,
            task_one_hot_dim=45,
            policy_config=SeqTransformerPolicyConfig(
                network_config=SwitchTransformerBlockConfig(
                    dim=256,
                    num_experts=8,
                    num_heads=4,
                    use_aux_loss=True,
                    causal=True,
                    mult=4,
                    layer_norm_exp=False,
                ),
                block_depth=4,
                use_tanh=False,
            ),
        ),
        training_config=CPDDAggerTrainingConfig(
            # 300k transitions/stage = 60k transitions/current task.
            total_steps=300_000,
            rollout_steps=10_000,
            batch_size=512,
            replay_fraction=0.3,
            current_stage_replay_fraction=0.2,
            # First iteration is expert-driven; later iterations approach the
            # learner distribution while every state remains teacher-labeled.
            teacher_beta_start=1.0,
            teacher_beta_end=0.05,
            # Evaluate after every two aggregation updates; evaluating all
            # previously seen tasks every update dominates late-stage runtime.
            evaluation_interval=2,
            expansion_warmup_iterations=1,
        ),
        teacher_configs=worker_configs,
        rollout_envs_per_task=8,
        replay_capacity_per_task=20_000,
        experts_per_stage=2,
        teacher_evaluation_episodes=20,
        evaluation_episodes=5,
        final_evaluation_episodes=20,
    )

    if args.track:
        if args.wandb_project is None or args.wandb_entity is None:
            raise ValueError("--wandb-project and --wandb-entity are required")
        run.enable_wandb(
            project=args.wandb_project,
            entity=args.wandb_entity,
            resume="allow",
        )

    run.start()


if __name__ == "__main__":
    main()
