from metaworld_algorithms.rl.algorithms import WorkerPPOConfig, PPOConfig
from metaworld_algorithms.config.rl import KickstartConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.networks import ContinuousActionPolicyConfig, VanillaNetworkConfig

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
    "push-v3": PPOConfig(
        num_tasks=1,
        gamma=0.99,
        policy_config=ContinuousActionPolicyConfig(
            network_config=VanillaNetworkConfig(
                width=512,depth=4,
                optimizer=OptimizerConfig(lr=3e-4, max_grad_norm=1.0),
            ),
            squash_tanh=False,
        ),
        vf_config=None,
        baseline_type="linear",
        num_epochs=16,
        num_gradient_steps=32,
        gae_lambda=0.97,
        normalize_advantages=False,
    ),
}

def get_all_worker_configs() -> dict[str, WorkerPPOConfig]:
    """Get all worker configs"""
    return worker_configs

def get_worker_config(env_name: str) -> WorkerPPOConfig:
    """Get config for a specific task, fallback to DEFAULT"""
    return worker_configs.get(env_name, worker_configs["DEFAULT"])