from dataclasses import dataclass
from pathlib import Path

import tyro

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    ValueFunctionConfig,
    QValueFunctionConfig,
)
from metaworld_algorithms.config.nn import VanillaNetworkConfig, PaCoConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.rl import OnPolicyTrainingConfig, OffPolicyTrainingConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import PPOConfig, MTSACConfig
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
        run_name=f"mtsac_teachers_{env_name}",
        seed=args.seed,
        data_dir=args.data_dir,
        env=MetaworldConfig(
            env_id="custom-mt-envs",
            envs_list=["reach-v3", "pick-place-v3", "pick-place-wall-v3", "box-close-v3", "shelf-place-v3"],
            terminate_on_success=False,
            use_one_hot=False,
        ),
        algorithm=MTSACConfig(
            num_tasks=5,
            gamma=0.99,
            actor_config=ContinuousActionPolicyConfig(
                network_config=VanillaNetworkConfig(
                    width=512, depth=4,
                    optimizer=OptimizerConfig(max_grad_norm=1.0),
                ),
                squash_tanh=False,
            ),
            critic_config=QValueFunctionConfig(
                network_config=VanillaNetworkConfig(
                    width=512, depth=4,
                    optimizer=OptimizerConfig(max_grad_norm=1.0),
                ),
            ),
            num_critics=2,
        ),
        training_config=OffPolicyTrainingConfig(
            total_steps=int(1e7),
            buffer_size=int(100_000 * 5),
            batch_size=6400,
            evaluation_frequency=int(1_000_000 // 500),
        ),
        checkpoint=False,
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