"""Train the 45-task continual student with on-policy DAgger distillation."""
# ruff: noqa: E402

import multiprocessing as mp

mp.set_start_method("spawn", force=True)

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import tyro

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    TaskEmbedderConfig,
)
from metaworld_algorithms.config.nn import (
    SwitchTransformerBlockConfig,
    VanillaNetworkConfig,
)
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import (
    CPDDAggerConfig,
    TEConfig,
)
from metaworld_algorithms.train_student_dagger import Run

try:
    from examples.long_cpd.teachers_config import worker_configs
except ModuleNotFoundError:
    from teachers_config import worker_configs


@dataclass(frozen=True)
class Args:
    seed: int = 42
    run_name: str = "mt45_cpd_dagger"
    data_dir: Path = Path("./run_results")
    teacher_dir: Path = Path("/data/models/hqj/metaworld/teachers")
    te_dir: Path = Path("./run_results/mt50_te_by_teacher")
    loss_type: Literal["mse", "kl", "reverse_kl"] = "mse"
    task_conditioning: Literal["none", "one_hot", "te"] = "none"
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None


def main() -> None:
    args = tyro.cli(Args)
    if args.task_conditioning == "none":
        task_context_dim = 0
    elif args.task_conditioning == "one_hot":
        task_context_dim = 45
    else:
        task_context_dim = 128

    run = Run(
        run_name=f"{args.run_name}",
        seed=args.seed,
        data_dir=args.data_dir,
        teacher_dir=args.teacher_dir,
        te_dir=args.te_dir,
        env=MetaworldConfig(
            env_id="MT50",
            terminate_on_success=False,
            use_one_hot=False,
        ),
        algorithm_config=CPDDAggerConfig(
            num_tasks=1,
            gamma=0.99,
            learning_rate=1e-4,
            weight_decay=0.0,
            max_grad_norm=1.0,
            loss_type=args.loss_type,
            num_epochs=3,
            task_conditioning=args.task_conditioning,
            task_context_dim=task_context_dim,
            policy_config=ContinuousActionPolicyConfig(
                network_config=VanillaNetworkConfig(
                    width=512,
                    depth=4,
                    optimizer=OptimizerConfig(lr=1e-4, max_grad_norm=1.0),
                ),
                squash_tanh=False,
            ),
        ),
        teacher_configs=worker_configs,
        task_embedding_config=TEConfig(
            learning_rate=5e-5,
            obs_dim=39,
            seq_len=256,
            act_dim=4,
            temperature=0.1,
            batch_size=16,
            policy_config=TaskEmbedderConfig(
                embedding_dim=128,
                hidden_dim=256,
                network_config=SwitchTransformerBlockConfig(
                    dim=256,
                    use_aux_loss=False,
                    causal=False,
                    layer_norm_exp=False,
                ),
                block_depth=2,
            ),
        ),
        rounds_per_stage=6,
        # Match the off-policy budget: 60k fresh transitions per task/stage.
        # The runner divides this total across the six DAgger rounds.
        on_policy_steps_per_task_per_stage=60_000,
        rollout_envs_per_task=10,
        bootstrap_teacher_steps_per_task=5_000,
        on_policy_fraction=0.7,
        replay_capacity_per_task=10_000,
        batch_size=512,
        evaluation_episodes=10,
        final_evaluation_episodes=20,
        load_task_embedder=args.task_conditioning == "te",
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
