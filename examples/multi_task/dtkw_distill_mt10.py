from dataclasses import dataclass
from pathlib import Path
import tyro

from metaworld_algorithms.config.networks import ContinuousActionPolicyConfig
from metaworld_algorithms.config.nn import (
    VanillaNetworkConfig, 
    SwitchTransformerBlockConfig,
    MOOREConfig,
    NoiseBlockMoEConfig,
)
from metaworld_algorithms.config.networks import (
    DistillTransformerPolicyConfig, 
    ContinuousActionPolicyConfig, 
    SeqTransformerPolicyConfig,
)
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.rl import OnPolicyTrainingConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.distribute_run import DistributeRun
from metaworld_algorithms.rl.algorithms import (
    WorkerPPOConfig,
    DTKWConfig, 
)
from metaworld_algorithms.config.rl import KickstartConfig

@dataclass(frozen=True)
class Args:
    seed: int = 1
    track: bool = True
    wandb_project: str | None = None
    wandb_entity: str | None = None
    data_dir: Path = Path("./run_results")

def main() -> None:
    args = tyro.cli(Args)
    
    run = DistributeRun(
        run_name="ppo_baseline",
        seed=args.seed,
        data_dir=Path("/tmp/metaworld_data"),
        env=MetaworldConfig(
            env_id="MT50",
            terminate_on_success=True,
            use_one_hot=True,
            evaluation_num_episodes=100,
        ),
        envs=None,
        central_algorithm_config = DTKWConfig(
            num_tasks=50,
            test_envs=10,
            learning_rate=6e-5,
            distill_loss = "KL",
            policy_config=DistillTransformerPolicyConfig(
                # network_config=VanillaNetworkConfig(
                #     optimizer=OptimizerConfig(lr=3e-4, max_grad_norm=1.0),
                # ),
                network_config=MOOREConfig(
                    num_tasks=10,
                    depth=3,
                    width=128,
                    num_experts=8,
                    optimizer=OptimizerConfig(lr=6e-5, max_grad_norm=1.0),
                ),
                block_depth=3,
            ),
            hidden_size= 128,
            distill_num_epochs = 32,
        ),
        worker_algorithm_config = WorkerPPOConfig(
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
        ),
        test_worker_config = WorkerPPOConfig(
            num_tasks=50,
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
        ),
        worker_training_config = OnPolicyTrainingConfig(
            total_steps=65536,
        ),
        load_pretrained=False,
        load_cm_path="first_stage_cm",
        use_sync_wandb=False,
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