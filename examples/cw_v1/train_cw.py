from __future__ import annotations

import multiprocessing as mp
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

mp.set_start_method("spawn", force=True)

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
from metaworld_algorithms.cw_v1.tasks import CW10_V1, CW20_V1, task_instance_keys
from metaworld_algorithms.envs.continual_world_v1 import ContinualWorldV1Config
from metaworld_algorithms.rl.algorithms import CPDConfig, WorkerPPOConfig
from metaworld_algorithms.cw_v1.train_student import Run as FixedERRun
from metaworld_algorithms.cw_v1.train_student_baselines import Run as BaselineRun
from metaworld_algorithms.cw_v1.train_student_independent import Run as IndependentRun

from examples.cw_v1.train_ppo_teachers_cw10 import (
    DEFAULT_BASELINE_TYPE,
    DEFAULT_GSDE_NOISE_STD,
    DEFAULT_TEACHER_ALGORITHM,
    _teacher_config,
)


@dataclass(frozen=True)
class Args:
    seed: int = 42
    run_name: str | None = None
    benchmark: Literal["cw10", "cw20"] = "cw10"
    experiment: Literal["cpd_er", "finetune", "ewc", "kl", "independent"] = "cpd_er"
    data_dir: Path = Path("./run_results")
    teacher_dir: Path = Path("./run_results/cw_v1_gsde_ppo_teachers")
    teacher_source: Literal["offline", "continual_world_sac", "metaworld_algorithms"] = "offline"
    offline_data_dir: Path = Path("./run_results/cw_v1_offline_data")
    teacher_success_path: Path | None = None
    continual_world_root: Path = Path("~/continual_world")
    randomization: Literal[
        "deterministic",
        "random_init_all",
        "random_init_fixed20",
        "random_init_small_box",
    ] = "random_init_all"
    teacher_algorithm: Literal["ppo", "gsde_ppo"] = DEFAULT_TEACHER_ALGORITHM
    teacher_baseline_type: Literal["mlp", "linear"] = DEFAULT_BASELINE_TYPE
    teacher_gsde_noise_std: float = DEFAULT_GSDE_NOISE_STD
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    resume: bool = False
    resume_stage: int | None = None
    max_collect_devices: int = 4
    collect_workers_per_device: int = 16
    num_steps: int = 200 * 500
    distill_batch_size: int = 1024 * 8
    distill_num_epochs: int = 1000
    num_stage_checkpoints: int = 10
    eval_frequency: int = 0
    eval_num_episodes: int = 10
    ft_reference_eval_path: Path | None = None
    replay_ratio: float = 0.05
    replay_threshold: float = 0.5
    replay_buffer_capacity_episodes: int = 500
    ewc_lambda: float = 1
    ewc_fisher_samples: int = 2560
    ewc_fisher_batch_size: int = 256
    ewc_fisher_floor: float = 1e-5
    kl_lambda: float = 0.1
    use_trac: bool = False


def _test_worker_config() -> WorkerPPOConfig:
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


def _central_algorithm_config(
    args: Args,
    experiment: str,
    num_curriculum_tasks: int,
) -> CPDConfig:
    continual_regularization = {
        "cpd_er": "none",
        "finetune": "none",
        "ewc": "ewc",
        "kl": "kl",
        "independent": "none",
    }[experiment]
    return CPDConfig(
        num_tasks=1,
        learning_rate=1e-5,
        distill_loss="MSE",
        use_trac=args.use_trac,
        policy_config=SeqTransformerPolicyConfig(
            network_config=SwitchTransformerBlockConfig(
                dim=256,
                use_aux_loss=True,
                num_experts=16,
                causal=True,
                mult=4,
                layer_norm_exp=False,
            ),
            block_depth=1,
            use_tanh=False,
        ),
        hidden_size=256,
        use_tanh=False,
        moe_vis=True,
        orthogonal_grad_projection=True,
        router_replay_loss_coef=0.1 if experiment == "cpd_er" else 0.0,
        router_replay_experts_per_task=2,
        continual_regularization=continual_regularization,
        ewc_lambda=args.ewc_lambda if experiment == "ewc" else 0.0,
        ewc_fisher_samples=args.ewc_fisher_samples,
        ewc_fisher_batch_size=args.ewc_fisher_batch_size,
        ewc_fisher_floor=args.ewc_fisher_floor,
        kl_lambda=args.kl_lambda if experiment == "kl" else 0.0,
        aux_loss_coef=0.01,
        aux_loss_min_coef=0.0,
        aux_loss_decay_per_1000_steps=2e-3,
        router_full_balance_loss_coef=0.01,
        router_task_specialization_loss_coef=0.1,
        router_task_specialization_num_tasks=num_curriculum_tasks,
    )


def build_run(args: Args) -> FixedERRun | BaselineRun | IndependentRun:
    teacher_config = _teacher_config(
        algorithm=args.teacher_algorithm,
        baseline_type=args.teacher_baseline_type,
        gsde_noise_std=args.teacher_gsde_noise_std,
    )
    experiment = str(args.experiment).lower()
    if experiment not in {"cpd_er", "finetune", "ewc", "kl", "independent"}:
        raise ValueError(f"Unsupported CW-v1 experiment: {args.experiment}")
    benchmark = str(args.benchmark).lower()
    if benchmark not in {"cw10", "cw20"}:
        raise ValueError(f"Unsupported CW-v1 benchmark: {args.benchmark}")
    benchmark_id = benchmark.upper()
    raw_curriculum_tasks = list(CW10_V1 if benchmark == "cw10" else CW20_V1)
    if benchmark == "cw20":
        curriculum_tasks, task_instance_to_env_name = task_instance_keys(
            raw_curriculum_tasks
        )
    else:
        curriculum_tasks = list(raw_curriculum_tasks)
        task_instance_to_env_name = {
            task: task for task in raw_curriculum_tasks
        }
    if args.num_stage_checkpoints <= 0:
        raise ValueError("num_stage_checkpoints must be positive.")
    if args.distill_num_epochs % args.num_stage_checkpoints != 0:
        raise ValueError(
            "distill_num_epochs must be divisible by num_stage_checkpoints so "
            "every stage has the requested number of saved checkpoints."
        )
    run_name = args.run_name or f"{benchmark}_v1_{experiment}"
    teacher_success_path = (
        args.teacher_success_path
        if args.teacher_success_path is not None
        else args.data_dir.absolute() / run_name / "teacher_eval_meta.json"
    )
    run_cls: type[FixedERRun] | type[BaselineRun] | type[IndependentRun]
    if experiment == "cpd_er":
        run_cls = FixedERRun
    elif experiment == "independent":
        run_cls = IndependentRun
    else:
        run_cls = BaselineRun

    common_kwargs = dict(
        run_name=run_name,
        seed=args.seed,
        data_dir=args.data_dir,
        teacher_dir=args.teacher_dir,
        env=ContinualWorldV1Config(
            env_id=benchmark_id,
            tasks=raw_curriculum_tasks,
            task_keys=curriculum_tasks,
            continual_world_root=args.continual_world_root,
            randomization=args.randomization,
            vector_strategy="sync",
            max_episode_steps=200,
            terminate_on_success=True,
            use_one_hot=False,
        ),
        central_algorithm_config=_central_algorithm_config(
            args,
            experiment,
            len(curriculum_tasks),
        ),
        test_worker_config=_test_worker_config(),
        teacher_configs={"DEFAULT": teacher_config},
        teacher_source=args.teacher_source,
        offline_data_dir=(
            args.offline_data_dir
            if args.teacher_source in {"offline", "continual_world_sac"}
            else None
        ),
        teacher_success_path=(
            teacher_success_path
            if args.teacher_source in {"offline", "continual_world_sac"}
            else None
        ),
        offline_data_required=args.teacher_source in {"offline", "continual_world_sac"},
        curriculum_tasks=curriculum_tasks,
        task_instance_to_env_name=task_instance_to_env_name,
        distill_batch_size=args.distill_batch_size,
        distill_num_epochs=args.distill_num_epochs,
        save_frequency=args.distill_num_epochs // args.num_stage_checkpoints,
        eval_frequency=args.eval_frequency,
        eval_num_episodes=args.eval_num_episodes,
        ft_reference_eval_path=(
            args.ft_reference_eval_path
            if args.ft_reference_eval_path is not None
            else (
                args.data_dir.absolute()
                / f"{benchmark}_v1_finetune"
                / "online_eval_meta.json"
                if experiment == "cpd_er"
                else None
            )
        ),
        eval_terminate_on_success=False,
        num_steps=args.num_steps,
        max_collect_devices=args.max_collect_devices,
        collect_workers_per_device=args.collect_workers_per_device,
        stage_group_size=len(curriculum_tasks) if experiment == "independent" else 1,
        # FT compares every sequential method to an external finetune curve,
        # so legacy per-stage base_* models are redundant.
        save_single_task_baselines=False,
        # Include the actual pre-update state in each checkpoint AUC curve.
        save_stage_zero_checkpoint=experiment != "independent",
        use_replay=experiment == "cpd_er",
        replay_ratio=args.replay_ratio if experiment == "cpd_er" else 0.0,
        replay_threshold=args.replay_threshold if experiment == "cpd_er" else 0.0,
        replay_buffer_capacity_episodes=(
            args.replay_buffer_capacity_episodes
            if experiment == "cpd_er"
            else None
        ),
        replay_buffer_replacement="balanced_reservoir",  # ["balanced_reservoir", "dpp", "balanced_k_center"]
        use_expand=False,
        num_experts_to_add=1,
        max_experts=16,
        expansion_decision="router_saturation",
        router_saturation_threshold=0.5,
        router_target_bias_boost=0.0,
        router_gate_freeze_warmup_steps=1500,
        disable_param_freeze=True,
        reset_aux_loss_each_stage=True,
        plateau_threshold=0.0,
        plateau_patience=3,
        resume=args.resume,
        resume_stage=args.resume_stage,
        resume_load_cka_state=True,
    )
    if experiment in {"finetune", "ewc", "kl"}:
        common_kwargs["baseline"] = experiment
    return run_cls(**common_kwargs)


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
