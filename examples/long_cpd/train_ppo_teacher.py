from dataclasses import dataclass
from pathlib import Path

import tyro

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    ValueFunctionConfig,
    # ValueFunctionConfig,
)
from metaworld_algorithms.config.nn import VanillaNetworkConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.rl import OnPolicyTrainingConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import PPOConfig, GsdePPOConfig
from metaworld_algorithms.train_teacher import Run


@dataclass(frozen=True)
class Args:
    seed: int = 42
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    data_dir: Path = Path("./run_results")
    resume: bool = False
    env_name: str | None = None


def main() -> None:
    args = tyro.cli(Args)

    if args.env_name is not None:
        env_name = args.env_name
    else:
        env_name = "push-v3"

    run = Run(
        run_name=f"gsde_ppo_teachers_{env_name}",
        seed=args.seed,
        data_dir=args.data_dir,
        env=MetaworldConfig(
            env_id="MT1",
            env_name=env_name,
            terminate_on_success=False,
            use_one_hot=False,
        ),
        # env=MetaworldConfig(
        #     env_id="custom-mt-envs",
        #     envs_list=["reach-v3", "pick-place-v3", "pick-place-wall-v3", "stick-push-v3", "stick-pull-v3"],
        #     terminate_on_success=False,
        #     use_one_hot=False,
        # ),
        algorithm=GsdePPOConfig(
            num_tasks=1,
            gamma=0.99,
            policy_config=ContinuousActionPolicyConfig(
                network_config=VanillaNetworkConfig(
                    width=256,depth=3,
                    optimizer=OptimizerConfig(lr=3e-4, max_grad_norm=1.0),
                ),
                squash_tanh=True,
            ),
            vf_config=ValueFunctionConfig(
                network_config=VanillaNetworkConfig(
                    width=256,depth=3,
                    optimizer=OptimizerConfig(lr=3e-4, max_grad_norm=1.0),
                )
            ),
            # vf_config=None,
            baseline_type="mlp",
            num_epochs=16,
            num_gradient_steps=32,
            gae_lambda=0.97,
            normalize_advantages=True,
            clip_eps=0.2,
            entropy_coefficient=0.005,
            gsde_noise_std=0.15,
        ),
        training_config=OnPolicyTrainingConfig(
            total_steps=int(1e7), # 2e7
            rollout_steps=20_000,
            evaluation_frequency=100_000 // 500,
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
    # run.test()


if __name__ == "__main__":
    main()
