import multiprocessing as mp

mp.set_start_method("spawn", force=True)

from dataclasses import dataclass
from pathlib import Path
import tyro

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    BRMoEPolicyConfig,
)
from metaworld_algorithms.config.nn import VanillaNetworkConfig, BRMoEBlockConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import WorkerPPOConfig
from metaworld_algorithms.train_student import Run
from metaworld_algorithms.rl.algorithms import CPDConfig
from metaworld_algorithms.config.rl import KickstartConfig

try:
    from examples.long_cpd.teachers_config import worker_configs
except ModuleNotFoundError:
    from teachers_config import worker_configs


@dataclass(frozen=True)
class Args:
    seed: int = 42
    run_name: str = "mt50_cpd_br_moe"
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    data_dir: Path = Path("./run_results")
    teacher_dir: Path = Path("/data/models/hqj/metaworld/teachers")
    resume: bool = False
    resume_stage: int | None = None
    resume_load_cka_state: bool = True
    max_collect_devices: int = 2
    collect_workers_per_device: int = 16


def main() -> None:
    args = tyro.cli(Args)

    run = Run(
        run_name=args.run_name,
        seed=args.seed,
        data_dir=args.data_dir,
        teacher_dir=args.teacher_dir,
        env=MetaworldConfig(
            env_id="MT50",
            terminate_on_success=True,
            use_one_hot=False,
        ),
        central_algorithm_config=CPDConfig(
            num_tasks=1,
            learning_rate=1e-5,
            distill_loss="MSE",
            policy_config=BRMoEPolicyConfig(
                network_config=BRMoEBlockConfig(
                    dim=256,
                    num_experts=32,
                    num_task_routers=20,
                    top_m_routers=2,
                    top_k_experts=3,
                    expert_hidden_dim=64,
                    shared_hidden_dim=256,
                    use_aux_loss=True,
                    use_shared_expert=True,
                    causal=True,
                    mult=4,
                    dropout_rate=0.05,
                ),
                block_depth=1,
                use_tanh=False,
            ),
            hidden_size=256,
            use_tanh=False,
            moe_vis=True,
            use_task_id=True,
            task_router_loss_coef=1.0,
        ),
        test_worker_config=WorkerPPOConfig(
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
        ),
        teacher_configs=worker_configs,
        # training config
        distill_batch_size=1024*8,
        distill_total_steps=10000,
        log_frequency=500,
        save_frequency=10000 // 5,
        eval_num_episodes=20,
        num_steps=60000,
        max_collect_devices=args.max_collect_devices,
        collect_workers_per_device=args.collect_workers_per_device,
        # replay config
        use_replay=True,
        replay_ratio=0.05,
        replay_merge_ratio=1.0,
        # expansion config
        use_expand=False,
        num_experts_to_add=2,
        max_experts=16,
        # freeze config.
        disable_param_freeze=True,
        plateau_threshold=1e-5,
        plateau_patience=3,
        # resume config
        resume=args.resume,
        resume_stage=args.resume_stage,
        resume_load_cka_state=args.resume_load_cka_state,
    )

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
