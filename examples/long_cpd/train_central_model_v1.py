import multiprocessing as mp

# 这句是关键。它必须在任何可能初始化CUDA的库（如JAX）被导入之前调用。
# 它告诉 multiprocessing 使用一种对CUDA更友好的方式来创建新进程。
mp.set_start_method("spawn", force=True)

from dataclasses import dataclass
from pathlib import Path
import tyro

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    SeqTransformerPolicyConfig,
)
from metaworld_algorithms.config.nn import VanillaNetworkConfig, SwitchTransformerBlockConfig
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
    run_name: str = "mt50_cpd"
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    data_dir: Path = Path("./run_results")
    teacher_dir: Path = Path("/data/models/hqj/metaworld/teachers")
    resume: bool = False
    resume_stage: int | None = None
    resume_load_cka_state: bool = True
    max_collect_devices: int = 4
    collect_workers_per_device: int = 20
    train: bool = False

def main() -> None:
    args = tyro.cli(Args)
    
    run = Run(
        run_name=f"{args.run_name}",
        seed=args.seed,
        data_dir=args.data_dir,
        teacher_dir=args.teacher_dir,
        env=MetaworldConfig(
            env_id="MT50",
            terminate_on_success=True,
            use_one_hot=False,
        ),
        central_algorithm_config = CPDConfig(
            num_tasks=1,
            learning_rate=1e-5,
            distill_loss = "MSE",
            policy_config=SeqTransformerPolicyConfig(
                network_config=SwitchTransformerBlockConfig(
                    dim=256,           # 需要与central_algorithm的hidden_size保持一致
                    use_aux_loss=True, 
                    num_experts=16,causal= True,
                    mult=4, layer_norm_exp=False
                ),
                block_depth=1,
                use_tanh = False,
            ),
            hidden_size=256,
            use_tanh = False,
            moe_vis = True,
            orthogonal_grad_projection=True,
            orthogonal_grad_projection_scope="moe",
            router_replay_loss_coef=0.5,
            router_current_target_loss_coef=0.1,
            router_replay_experts_per_task=2,
        ),
        test_worker_config = WorkerPPOConfig(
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
                ks_loss_method="KL"  # MSE or KL
            ),
            use_expert_policy=False,  # 是否使用专家策略进行评估
        ),
        teacher_configs=worker_configs,
        distill_batch_size=1024*10,
        distill_total_steps=10000,
        log_frequency=500,
        save_frequency=10000 // 4,
        eval_num_episodes=20,
        num_steps=500 * 200,
        max_collect_devices=args.max_collect_devices,
        collect_workers_per_device=args.collect_workers_per_device,
        # replay params
        use_replay=True,
        replay_ratio=0.05,
        replay_merge_ratio=2.0,
        # expand params
        use_expand=False,
        num_experts_to_add=1,
        max_experts=40,
        expansion_decision="router_saturation",
        router_saturation_threshold=0.5,
        router_target_bias_boost=0.0,
        router_gate_freeze_warmup_steps=1500,
        # freeze params
        disable_param_freeze=True,
        plateau_threshold=0.0,
        plateau_patience=3,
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

    if not args.train:
        run.test(
            num_episodes=20,
            poll_interval=30,
            wait_for_training=True,
        )
    else:
        run.start()

if __name__ == "__main__":
    main()
