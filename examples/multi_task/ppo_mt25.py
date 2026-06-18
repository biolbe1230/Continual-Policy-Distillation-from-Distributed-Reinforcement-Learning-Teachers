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
from metaworld_algorithms.config.nn import VanillaNetworkConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.rl import OnPolicyTrainingConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import PPOConfig
from metaworld_algorithms.run import Run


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

    run = Run(
        run_name="mt25_ppo_lfb",
        seed=args.seed,
        data_dir=args.data_dir,
        env=MetaworldConfig(
            env_id="MT25",
            # env_name="reach-v3",
            terminate_on_success=False,
        ),
        algorithm=PPOConfig(
            num_tasks=25,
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
        ),
        training_config=OnPolicyTrainingConfig(
            total_steps=int(1e5), #2e7
            rollout_steps=10_000,
            evaluation_frequency=1_000_000 // 500,
        ),
        kickstart_algorithm_config=PPOConfig(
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
        ),
        kickstart_training_config=OnPolicyTrainingConfig(
            total_steps=int(1e7), #2e7
            rollout_steps=10_000,
            evaluation_frequency=1_000_000 // 500,
        ),

        checkpoint=True,
        resume=args.resume,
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
