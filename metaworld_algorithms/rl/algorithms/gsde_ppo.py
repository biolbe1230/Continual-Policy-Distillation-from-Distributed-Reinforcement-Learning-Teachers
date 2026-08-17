from dataclasses import dataclass
from typing import Literal
from typing_extensions import override

import distrax
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from flax.training.train_state import TrainState
from jaxtyping import Array, Float, PRNGKeyArray

from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    ValueFunctionConfig,
)
from metaworld_algorithms.config.rl import AlgorithmConfig
from metaworld_algorithms.rl.networks import GsdeContinuousActionPolicy, ValueFunction
from metaworld_algorithms.types import Action, Observation

from .ppo import PPO


@jax.jit
def _eval_gsde_action(
    policy: TrainState,
    observation: Observation,
    noise_matrix: Float[Array, "latent_dim action_dim"],
    noise_std: float,
) -> Action:
    dist: distrax.Distribution
    dist, latent = policy.apply_fn(policy.params, observation, return_latent=True)
    action = dist.mode() + noise_std * (latent @ noise_matrix)
    return jnp.clip(action, -1.0, 1.0)


@dataclass(frozen=True)
class GsdePPOConfig(AlgorithmConfig):
    policy_config: ContinuousActionPolicyConfig = ContinuousActionPolicyConfig()
    vf_config: ValueFunctionConfig | None = ValueFunctionConfig()
    clip_eps: float = 0.2
    baseline_type: Literal["linear", "mlp"] = "mlp"
    entropy_coefficient: float = 5e-3
    vf_coefficient: float = 0.001
    normalize_advantages: bool = True
    gae_lambda: float = 0.97
    num_gradient_steps: int = 32
    num_epochs: int = 16
    gsde_noise_std: float = 0.15


class GsdePPO(PPO):
    gsde_noise_matrix: Array
    gsde_noise_std: float = struct.field(pytree_node=False)

    @override
    @staticmethod
    def initialize(config: GsdePPOConfig, env_config: EnvConfig, seed: int = 1) -> "GsdePPO":
        assert isinstance(env_config.action_space, gym.spaces.Box), (
            "Non-box spaces currently not supported."
        )
        assert isinstance(env_config.observation_space, gym.spaces.Box), (
            "Non-box spaces currently not supported."
        )

        master_key = jax.random.PRNGKey(seed)
        algorithm_key, actor_init_key, vf_init_key, noise_key = jax.random.split(master_key, 4)
        dummy_obs = jnp.array(
            [env_config.observation_space.sample() for _ in range(config.num_tasks)]
        )

        policy_net = GsdeContinuousActionPolicy(
            int(np.prod(env_config.action_space.shape)), config=config.policy_config
        )
        policy = TrainState.create(
            apply_fn=policy_net.apply,
            params=policy_net.init(actor_init_key, dummy_obs),
            tx=config.policy_config.network_config.optimizer.spawn(),
        )

        _, latent = policy.apply_fn(policy.params, dummy_obs, return_latent=True)
        action_dim = int(np.prod(env_config.action_space.shape))
        latent_dim = latent.shape[-1]
        noise_matrix = jax.random.normal(noise_key, (latent_dim, action_dim))
        noise_matrix = noise_matrix / jnp.sqrt(jnp.asarray(latent_dim, dtype=jnp.float32))

        value_function = None
        if config.vf_config is not None:
            assert config.baseline_type == "mlp", (
                "MLP baseline must be specified if vf_config is provided"
            )
            vf_net = ValueFunction(config.vf_config)
            value_function = TrainState.create(
                apply_fn=vf_net.apply,
                params=vf_net.init(vf_init_key, dummy_obs),
                tx=config.vf_config.network_config.optimizer.spawn(),
            )

        return GsdePPO(
            num_tasks=config.num_tasks,
            policy=policy,
            value_function=value_function,
            key=algorithm_key,
            gamma=config.gamma,
            clip_eps=config.clip_eps,
            baseline_type=config.baseline_type,
            entropy_coefficient=config.entropy_coefficient,
            vf_coefficient=config.vf_coefficient,
            normalize_advantages=config.normalize_advantages,
            gae_lambda=config.gae_lambda,
            num_gradient_steps=config.num_gradient_steps,
            num_epochs=config.num_epochs,
            gsde_noise_matrix=noise_matrix,
            gsde_noise_std=config.gsde_noise_std,
        )

    @override
    def eval_action(self, observations: Observation) -> Action:
        return jax.device_get(
            _eval_gsde_action(
                self.policy,
                observations,
                self.gsde_noise_matrix,
                self.gsde_noise_std,
            )
        )
