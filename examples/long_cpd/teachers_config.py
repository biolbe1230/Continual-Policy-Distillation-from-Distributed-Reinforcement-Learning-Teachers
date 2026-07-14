from metaworld_algorithms.rl.algorithms import WorkerPPOConfig, PPOConfig, GsdePPOConfig
from metaworld_algorithms.config.rl import KickstartConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.networks import ContinuousActionPolicyConfig, VanillaNetworkConfig, ValueFunctionConfig

ppo_teacher_config = PPOConfig(
    num_tasks=1,
    gamma=0.99,
    policy_config=ContinuousActionPolicyConfig(
        network_config=VanillaNetworkConfig(
            width=256,
            depth=3,
            optimizer=OptimizerConfig(lr=3e-4, max_grad_norm=1.0),
        ),
        squash_tanh=True,
    ),
    vf_config=ValueFunctionConfig(
        network_config=VanillaNetworkConfig(
            width=256,
            depth=3,
            optimizer=OptimizerConfig(lr=3e-4, max_grad_norm=1.0),
        )
    ),
    baseline_type="mlp",
    num_epochs=16,
    num_gradient_steps=32,
    gae_lambda=0.97,
    normalize_advantages=True,
    clip_eps=0.1,
    entropy_coefficient=0.005,
)

gsde_ppo_teacher_config = GsdePPOConfig(
    num_tasks=1,
    gamma=0.99,
    policy_config=ContinuousActionPolicyConfig(
        network_config=VanillaNetworkConfig(
            width=256,
            depth=3,
            optimizer=OptimizerConfig(lr=3e-4, max_grad_norm=1.0),
        ),
        squash_tanh=True,
    ),
    vf_config=ValueFunctionConfig(
        network_config=VanillaNetworkConfig(
            width=256,
            depth=3,
            optimizer=OptimizerConfig(lr=3e-4, max_grad_norm=1.0),
        )
    ),
    baseline_type="mlp",
    num_epochs=16,
    num_gradient_steps=32,
    gae_lambda=0.97,
    normalize_advantages=True,
    clip_eps=0.1,
    entropy_coefficient=0.005,
    gsde_noise_std=0.15,
)

worker_configs = {
    "DEFAULT": WorkerPPOConfig(
        num_tasks=10,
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
            ks_loss_method="KL"
        ),
        use_expert_policy=False,
    ),
    "push-v3": ppo_teacher_config,
    "shelf-place-v3": ppo_teacher_config,
    "soccer-v3": ppo_teacher_config,
    "stick-pull-v3": ppo_teacher_config,
    "push-wall-v3": ppo_teacher_config,
    "bin-picking-v3": gsde_ppo_teacher_config,
    "pick-place-wall-v3": gsde_ppo_teacher_config,
    "hand-insert-v3": gsde_ppo_teacher_config,
    "coffee-push-v3": gsde_ppo_teacher_config,
    "peg-unplug-side-v3": gsde_ppo_teacher_config,
}

def get_all_worker_configs() -> dict[str, WorkerPPOConfig | PPOConfig]:
    """Get all worker configs."""
    return worker_configs

def get_worker_config(env_name: str) -> WorkerPPOConfig | PPOConfig:
    """Get config for a specific task, fallback to DEFAULT."""
    return worker_configs.get(env_name, worker_configs["DEFAULT"])
