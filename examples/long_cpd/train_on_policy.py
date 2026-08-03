"""Train the MT40 central model with pure on-policy distillation."""
# ruff: noqa: E402

import multiprocessing as mp

# AsyncVectorEnv workers must not fork a process after JAX initializes CUDA.
mp.set_start_method("spawn", force=True)

from dataclasses import dataclass
from pathlib import Path

import tyro

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    SeqTransformerPolicyConfig,
)
from metaworld_algorithms.config.nn import (
    SwitchTransformerBlockConfig,
    VanillaNetworkConfig,
)
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.rl import KickstartConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import CPDDAggerConfig, WorkerPPOConfig
from metaworld_algorithms.train_student_opd import OnPolicyDistillationRun

try:
    from examples.long_cpd.teachers_config import worker_configs
except ModuleNotFoundError:
    from teachers_config import worker_configs

NUM_STEPS = int(1e7)
CKPT_INTERVAL = NUM_STEPS // 4
BATCH_SIZE = 1024 * 10
LOG_FREQUENCY = BATCH_SIZE * 50

@dataclass(frozen=True)
class Args:
    seed: int = 42
    run_name: str = "mt40_opd"
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    data_dir: Path = Path("./run_results")
    teacher_dir: Path = Path("/data/models/hqj/metaworld/teachers")
    resume: bool = False
    resume_stage: int | None = None
    max_collect_devices: int = 4
    collect_workers_per_device: int = 20


def _worker_config() -> WorkerPPOConfig:
    return WorkerPPOConfig(
        num_tasks=1,
        gamma=0.99,
        policy_config=ContinuousActionPolicyConfig(
            network_config=VanillaNetworkConfig(
                optimizer=OptimizerConfig(lr=3e-4, max_grad_norm=1.0),
            ),
            squash_tanh=False,
        ),
        vf_config=None,
        baseline_type="linear",
        num_epochs=16,
        num_gradient_steps=32,
        gae_lambda=0.97,
        target_kl=None,
        clip_vf_loss=False,
        normalize_advantages=False,
        use_kickstart=False,
        use_sync_wandb=True,
        kickstart_config=KickstartConfig(
            aneal_kl=False,
            ks_steps=10000,
            ks_weight=0.5,
            ks_loss_method="KL",
        ),
        use_expert_policy=False,
    )


def _central_config(data_parallel_devices: int) -> CPDDAggerConfig:
    return CPDDAggerConfig(
        num_tasks=1,
        gamma=0.99,
        learning_rate=1e-5,
        max_grad_norm=1.0,
        loss_type="reverse_kl",
        num_epochs=1,
        min_std=1e-4,
        aux_loss_coefficient=1e-3,
        hidden_size=256,
        sequence_length=1,
        use_task_one_hot=False,
        task_one_hot_dim=40,
        reference_regularization=False,
        reference_kl_coefficient=0.0,
        parameter_l2_coefficient=0.0,
        data_parallel_devices=data_parallel_devices,
        policy_config=SeqTransformerPolicyConfig(
            network_config=SwitchTransformerBlockConfig(
                dim=256,
                use_aux_loss=True,
                num_experts=16,
                num_heads=4,
                causal=True,
                mult=4,
                layer_norm_exp=False,
            ),
            block_depth=1,
            use_tanh=False,
        ),
    )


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
        central_algorithm_config=_central_config(args.max_collect_devices),
        test_worker_config=_worker_config(),
        teacher_configs=worker_configs,
        distill_batch_size=BATCH_SIZE,
        log_frequency=LOG_FREQUENCY,
        save_frequency=CKPT_INTERVAL,
        num_steps=NUM_STEPS,
        max_collect_devices=args.max_collect_devices,
        collect_workers_per_device=args.collect_workers_per_device,
        resume=args.resume,
        resume_stage=args.resume_stage,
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

    run.start()


if __name__ == "__main__":
    main()
