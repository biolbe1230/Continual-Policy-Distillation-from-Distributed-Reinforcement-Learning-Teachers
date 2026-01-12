from dataclasses import dataclass
from pathlib import Path
import multiprocessing as mp

# 这句是关键。它必须在任何可能初始化CUDA的库（如JAX）被导入之前调用。
# 它告诉 multiprocessing 使用一种对CUDA更友好的方式来创建新进程。
if __name__ == '__main__':
    try:
        mp.set_start_method('spawn')
    except RuntimeError:
        # set_start_method 只能被调用一次, 这是为了防止在交互式环境中重复运行报错
        pass
# <<-------------------------------->>

import tyro

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    # ValueFunctionConfig,
)
from metaworld_algorithms.config.nn import VanillaNetworkConfig, SwitchTransformerBlockConfig
from metaworld_algorithms.config.networks import DistillTransformerPolicyConfig, SeqTransformerPolicyConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.rl import OnPolicyTrainingConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import WorkerPPOConfig
from metaworld_algorithms.distribute_run import DistributeRun
from metaworld_algorithms.rl.algorithms import DTKWConfig
from metaworld_algorithms.config.rl import KickstartConfig
from metaworld_algorithms.config.utils import StdType


@dataclass(frozen=True)
class Args:
    seed: int = 1
    track: bool = True
    wandb_project: str | None = None
    wandb_entity: str | None = None
    data_dir: Path = Path("./run_results")
    resume: bool = False


def main() -> None:
    args = tyro.cli(Args)

    use_sync_wandb = True  # 配置训练过程中，wandb是否同步记录(不同步则使用并行多线程训练)

    run = DistributeRun(
        run_name="ppo50_2026_train",
        seed=args.seed,
        data_dir=args.data_dir,
        env=MetaworldConfig(
            env_id="MT50",
            terminate_on_success=False,
            use_one_hot=False,
        ),
        envs=None,
        central_algorithm_config = DTKWConfig(
            num_tasks=1,
            learning_rate=5e-5,
            distill_loss = "KL",
            policy_config=SeqTransformerPolicyConfig(
                network_config=SwitchTransformerBlockConfig(dim=256, use_aux_loss=True, causal= True),
                block_depth=6,
                use_tanh = False,
            ),
            hidden_size= 256,
            distill_num_epochs = 2,
            seq_len = 20,
            test_envs = 50,
            use_one_hot = False,
            use_action =False,
            use_demo = False,
            use_te = False,
            use_tanh = False,
        ),
        worker_algorithm_config=WorkerPPOConfig(
            num_tasks=1,
            gamma=0.99,
            policy_config=ContinuousActionPolicyConfig(
                network_config=VanillaNetworkConfig(
                    optimizer=OptimizerConfig(lr=5e-5, max_grad_norm=1.0),
                ),
                squash_tanh=True,
                std_type=StdType.MLP_HEAD
            ),
            vf_config=None,
            baseline_type="linear",
            num_epochs=20,
            num_gradient_steps=64,
            gae_lambda=0.97,
            target_kl=None,
            clip_vf_loss=False,
            use_sync_wandb=use_sync_wandb,
            normalize_advantages=True,
            use_kickstart=False,
            kickstart_config=KickstartConfig(
                aneal_kl=False,
                ks_steps=16*32*5,  # num_epochs*num_gradient_steps*rollout_times
                ks_weight=0.5,
                ks_loss_method="KL"  # MSE or KL
            ),
        ),
        worker_training_config=OnPolicyTrainingConfig(
            total_steps=int(5e6), #2e7
            rollout_steps=20_000,
            evaluation_frequency=100_000 // 1000,
        ),
        test_worker_config = WorkerPPOConfig(
            num_tasks=50,
            gamma=0.99,
            policy_config=ContinuousActionPolicyConfig(
                network_config=VanillaNetworkConfig(
                    optimizer=OptimizerConfig(lr=5e-4, max_grad_norm=1.0),
                ),
                squash_tanh=True,
                std_type=StdType.MLP_HEAD
            ),
            vf_config=None,
            baseline_type="linear",
            num_epochs=16,
            num_gradient_steps=32,
            gae_lambda=0.97,
            target_kl=None,
            clip_vf_loss=False,
            normalize_advantages=True,
            use_kickstart=False,
            use_sync_wandb=use_sync_wandb,
            kickstart_config=KickstartConfig(
                aneal_kl=False,
                ks_steps=10000, 
                ks_weight=0.5,
                ks_loss_method="KL"  # MSE or KL
            ),
        ),
        
        checkpoint=False,
        resume=args.resume,
        use_sync_wandb=use_sync_wandb,
        load_pretrained=False,
        load_cm_path="first_stage_cm",
        save_trained=True,
        save_cm_path="stage2_cm_test",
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
