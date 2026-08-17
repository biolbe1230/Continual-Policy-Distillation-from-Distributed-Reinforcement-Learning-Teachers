from dataclasses import dataclass
from functools import partial
import time
from typing import Callable, Literal
from typing_extensions import Self

import chex
import distrax
import gymnasium as gym
import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
from flax import struct
from flax.core import FrozenDict
from flax.training.train_state import TrainState
from gymnasium.vector.vector_env import AutoresetMode
from jaxtyping import Array, Float, PRNGKeyArray

from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    SeqTransformerPolicyConfig,
    ValueFunctionConfig,
)
from metaworld_algorithms.config.rl import OnPolicyTrainingConfig
from metaworld_algorithms.monitoring.utils import (
    get_logs,
    log as wandb_log,
    prefix_dict,
    pytree_histogram,
)
from metaworld_algorithms.rl.buffers import MultiTaskRolloutBuffer
from metaworld_algorithms.rl.networks import (
    ContinuousActionPolicy,
    SeqTransformerPolicy,
    ValueFunction,
)
from metaworld_algorithms.types import (
    Action,
    AuxPolicyOutputs,
    GymVectorEnv,
    LogDict,
    Observation,
    Rollout,
)

from .ppo import PPO, PPOConfig
from .utils import (
    LinearFeatureBaseline,
    accumulate_concatenated_metrics,
    compute_gae_scan,
    explained_variance,
)


@dataclass(frozen=True)
class RFTPPOConfig(PPOConfig):
    """PPO config for online reinforcement fine-tuning baselines."""

    policy_config: ContinuousActionPolicyConfig | SeqTransformerPolicyConfig = (
        ContinuousActionPolicyConfig()
    )
    hidden_size: int = 256
    seq_len: int = 1
    aux_loss_coef: float = 0.0


@dataclass(frozen=True)
class RFTPPOStageTrainingConfig(OnPolicyTrainingConfig):
    """Stage-local PPO fine-tuning config.

    total_steps counts environment transitions across all vector envs in the
    current task stage. save_frequency uses the same unit.
    """

    log_frequency: int = 10_000
    save_frequency: int = 100_000


@jax.jit
def _sample_mlp_action_dist_and_value(
    policy: TrainState,
    value_function: TrainState,
    observation: Observation,
    key: PRNGKeyArray,
) -> tuple[Action, Array, Action, Action, Array, PRNGKeyArray]:
    dist = policy.apply_fn(policy.params, observation)
    key, action_key = jax.random.split(key)
    action, action_log_prob = dist.sample_and_log_prob(seed=action_key)
    value = value_function.apply_fn(value_function.params, observation)
    return action, action_log_prob, dist.mode(), dist.stddev(), value, key


@jax.jit
def _sample_transformer_action_dist_and_value(
    policy: TrainState,
    value_function: TrainState,
    observation: Observation,
    key: PRNGKeyArray,
) -> tuple[Action, Array, Action, Action, Array, PRNGKeyArray]:
    dist, _ = policy.apply_fn(policy.params, observation, deterministic=True)
    key, action_key = jax.random.split(key)
    action, action_log_prob = dist.sample_and_log_prob(seed=action_key)
    value = value_function.apply_fn(value_function.params, observation)
    return action, action_log_prob, dist.mode(), dist.stddev(), value, key


@jax.jit
def _eval_mlp_action(policy: TrainState, observation: Observation) -> Action:
    dist = policy.apply_fn(policy.params, observation)
    return dist.mode()


@jax.jit
def _eval_transformer_action(policy: TrainState, observation: Observation) -> Action:
    dist, _ = policy.apply_fn(policy.params, observation, deterministic=True)
    return dist.mode()


class RFTPPO(PPO):
    policy_kind: str = struct.field(pytree_node=False)
    hidden_size: int = struct.field(pytree_node=False)
    seq_len: int = struct.field(pytree_node=False)
    aux_loss_coef: float = struct.field(pytree_node=False)
    num_experts: int = struct.field(pytree_node=False)

    @staticmethod
    def initialize(config: RFTPPOConfig, env_config: EnvConfig, seed: int = 1) -> "RFTPPO":
        assert isinstance(env_config.action_space, gym.spaces.Box)
        assert isinstance(env_config.observation_space, gym.spaces.Box)
        if config.vf_config is None or config.baseline_type != "mlp":
            raise ValueError("RFTPPO currently expects an MLP value function.")

        master_key = jax.random.PRNGKey(seed)
        algorithm_key, actor_init_key, vf_init_key = jax.random.split(master_key, 3)
        dummy_obs = jnp.array(
            [env_config.observation_space.sample() for _ in range(config.num_tasks)]
        )
        action_dim = int(np.prod(env_config.action_space.shape))

        if isinstance(config.policy_config, SeqTransformerPolicyConfig):
            policy_kind = "SeqTransformerPolicy"
            policy_net = SeqTransformerPolicy(
                action_dim=action_dim,
                config=config.policy_config,
                hidden_dim=config.hidden_size,
                seq_len=config.seq_len,
            )
            policy_params = policy_net.init(actor_init_key, dummy_obs)
            num_experts = int(
                getattr(config.policy_config.network_config, "num_experts", 1)
            )
        elif isinstance(config.policy_config, ContinuousActionPolicyConfig):
            policy_kind = "ContinuousActionPolicy"
            policy_net = ContinuousActionPolicy(
                action_dim=action_dim,
                config=config.policy_config,
            )
            policy_params = policy_net.init(actor_init_key, dummy_obs)
            num_experts = 1
        else:
            raise TypeError(f"Unsupported RFTPPO policy_config: {type(config.policy_config)}")

        policy = TrainState.create(
            apply_fn=policy_net.apply,
            params=policy_params,
            tx=config.policy_config.network_config.optimizer.spawn(),
        )
        vf_net = ValueFunction(config.vf_config)
        value_function = TrainState.create(
            apply_fn=vf_net.apply,
            params=vf_net.init(vf_init_key, dummy_obs),
            tx=config.vf_config.network_config.optimizer.spawn(),
        )
        return RFTPPO(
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
            policy_kind=policy_kind,
            hidden_size=config.hidden_size,
            seq_len=config.seq_len,
            aux_loss_coef=float(config.aux_loss_coef),
            num_experts=num_experts,
        )

    def _policy_dist_and_aux(self, params: FrozenDict, observations: Array):
        if self.policy_kind == "SeqTransformerPolicy":
            return self.policy.apply_fn(params, observations, deterministic=True)
        return self.policy.apply_fn(params, observations), {}

    def sample_action_and_aux(
        self,
        observation: Observation,
    ) -> tuple[Self, Action, AuxPolicyOutputs]:
        assert self.value_function is not None
        if self.policy_kind == "SeqTransformerPolicy":
            action, log_prob, mean, std, value, key = (
                _sample_transformer_action_dist_and_value(
                    self.policy,
                    self.value_function,
                    observation,
                    self.key,
                )
            )
        else:
            action, log_prob, mean, std, value, key = _sample_mlp_action_dist_and_value(
                self.policy,
                self.value_function,
                observation,
                self.key,
            )
        action, log_prob, mean, std, value = jax.device_get(
            (action, log_prob, mean, std, value)
        )
        return (
            self.replace(key=key),
            action,
            {
                "log_prob": log_prob,
                "mean": mean,
                "std": std,
                "value": value,
            },
        )

    def sample_action(self, observation: Observation) -> tuple[Self, Action]:
        self, action, _ = self.sample_action_and_aux(observation)
        return self, action

    def eval_action(self, observations: Observation) -> Action:
        if self.policy_kind == "SeqTransformerPolicy":
            return jax.device_get(_eval_transformer_action(self.policy, observations))
        return jax.device_get(_eval_mlp_action(self.policy, observations))

    def _prepare_rollout(
        self,
        data: Rollout,
        next_obs: Observation,
    ) -> Rollout:
        if data.advantages is not None and data.returns is not None:
            return data
        if self.baseline_type == "linear":
            values, returns = LinearFeatureBaseline.get_baseline_values_and_returns(
                data,
                self.gamma,
            )
            data = data._replace(values=values, returns=returns)
        else:
            assert self.value_function is not None
            last_values = self.value_function.apply_fn(
                self.value_function.params,
                next_obs,
            )
            data = compute_gae_scan(data, last_values, self.gamma, self.gae_lambda)
        return data

    @partial(jax.jit, donate_argnames=("self",))
    def _update_prepared_inner(self, data: Rollout) -> tuple[Self, LogDict]:
        assert data.advantages is not None and data.returns is not None
        assert data.values is not None and data.log_probs is not None
        diagnostic_logs = prefix_dict(
            "data",
            {
                **get_logs("advantages", data.advantages),
                **get_logs("returns", data.returns),
                **get_logs("values", data.values),
                **get_logs("rewards", data.rewards),
                **get_logs("actions", data.actions),
                **get_logs("num_episodes", data.dones.sum(axis=1), hist=False, std=False),
                "approx_entropy": -data.log_probs.mean(),
            },
        )

        def update_policy(policy: TrainState, data: Rollout) -> tuple[TrainState, LogDict]:
            advantages = data.advantages
            if self.normalize_advantages:
                advantages = (advantages - advantages.mean(axis=0, keepdims=True)) / (
                    advantages.std(axis=0, keepdims=True) + 1e-8
                )

            def policy_loss(params: FrozenDict):
                action_dist, aux = self._policy_dist_and_aux(params, data.observations)
                new_log_probs = action_dist.log_prob(data.actions)
                log_ratio = new_log_probs.reshape(data.log_probs.shape) - data.log_probs
                ratio = jnp.exp(log_ratio)
                approx_kl = jax.lax.stop_gradient(((ratio - 1) - log_ratio).mean())
                clip_fracs = jax.lax.stop_gradient(
                    (jnp.abs(ratio - 1.0) > self.clip_eps).mean()
                )
                pg_loss1 = -advantages * ratio
                pg_loss2 = -advantages * jnp.clip(
                    ratio,
                    1 - self.clip_eps,
                    1 + self.clip_eps,
                )
                pg_loss = jnp.maximum(pg_loss1, pg_loss2).mean()
                entropy_loss = action_dist.entropy().mean()
                aux_loss = jnp.asarray(aux.get("aux_loss", 0.0), dtype=jnp.float32)
                total_loss = (
                    pg_loss
                    - self.entropy_coefficient * entropy_loss
                    + self.aux_loss_coef * aux_loss
                )
                return total_loss, {
                    "metrics/entropy_loss": entropy_loss,
                    "metrics/policy_loss": pg_loss,
                    "metrics/approx_kl": approx_kl,
                    "metrics/clip_fracs": clip_fracs,
                    "losses/aux_loss": self.aux_loss_coef * aux_loss,
                }

            (_, logs), policy_grads = jax.value_and_grad(
                policy_loss,
                has_aux=True,
            )(policy.params)
            policy_grads_flat, _ = jax.flatten_util.ravel_pytree(policy_grads)
            grads_hist_dict = pytree_histogram(policy_grads["params"])
            policy = policy.apply_gradients(grads=policy_grads)
            policy_params_flat, _ = jax.flatten_util.ravel_pytree(policy.params["params"])
            param_hist_dict = pytree_histogram(policy.params["params"])
            return (
                policy,
                logs
                | {
                    "nn/policy_gradient_norm": jnp.linalg.norm(policy_grads_flat),
                    "nn/policy_parameter_norm": jnp.linalg.norm(policy_params_flat),
                    **prefix_dict("nn/policy_gradients", grads_hist_dict),
                    **prefix_dict("nn/policy_parameters", param_hist_dict),
                },
            )

        def update_value_function(vf: TrainState, data: Rollout) -> tuple[TrainState, LogDict]:
            def value_function_loss(params: FrozenDict):
                new_values = vf.apply_fn(params, data.observations)
                chex.assert_equal_shape((new_values, data.returns))
                vf_loss = 0.5 * ((new_values - data.returns) ** 2).mean()
                return self.vf_coefficient * vf_loss, {
                    "metrics/vf_loss": vf_loss,
                    "metrics/values": new_values.mean(),
                }

            (_, logs), vf_grads = jax.value_and_grad(
                value_function_loss,
                has_aux=True,
            )(vf.params)
            vf_grads_flat, _ = jax.flatten_util.ravel_pytree(vf_grads)
            grads_hist_dict = pytree_histogram(vf_grads["params"])
            vf = vf.apply_gradients(grads=vf_grads)
            vf_params_flat, _ = jax.flatten_util.ravel_pytree(vf.params)
            param_hist_dict = pytree_histogram(vf.params["params"])
            return (
                vf,
                logs
                | {
                    "nn/vf_gradient_norm": jnp.linalg.norm(vf_grads_flat),
                    "nn/vf_parameter_norm": jnp.linalg.norm(vf_params_flat),
                    **prefix_dict("nn/vf_gradients", grads_hist_dict),
                    **prefix_dict("nn/vf_parameters", param_hist_dict),
                },
            )

        def train_minibatch(carry, minibatch: Rollout):
            policy, vf = carry
            policy, policy_logs = update_policy(policy, minibatch)
            vf, vf_logs = update_value_function(vf, minibatch)
            return (policy, vf), (policy_logs | vf_logs)

        def train_epoch(carry, _):
            policy, vf, key, epoch_data = carry
            key, permutation_key = jax.random.split(key)
            rollout_size = epoch_data.observations.shape[0] * epoch_data.observations.shape[1]
            usable_size = (
                rollout_size // max(1, self.num_gradient_steps)
            ) * max(1, self.num_gradient_steps)
            permutation = jax.random.permutation(permutation_key, rollout_size)[:usable_size]
            minibatched_data = jax.tree.map(
                lambda x: x.reshape((rollout_size, *x.shape[2:])),
                epoch_data,
            )
            shuffled_data = jax.tree.map(
                lambda x: jnp.take(x, permutation, axis=0),
                minibatched_data,
            )
            minibatches = jax.tree.map(
                lambda x: x.reshape(self.num_gradient_steps, -1, *x.shape[1:]),
                shuffled_data,
            )
            (policy, vf), logs = jax.lax.scan(
                train_minibatch,
                (policy, vf),
                minibatches,
            )
            return (policy, vf, key, epoch_data), logs

        (policy, vf, key, _), logs = jax.lax.scan(
            train_epoch,
            (self.policy, self.value_function, self.key, data),
            None,
            length=self.num_epochs,
        )
        final_logs = {
            "metrics/explained_variance": explained_variance(
                data.values.reshape(-1),
                data.returns.reshape(-1),
            ),
            "rft/replay_fraction": (
                jnp.mean(data.valids)
                if data.valids is not None
                else jnp.asarray(0.0, dtype=jnp.float32)
            ),
        }
        final_logs.update(accumulate_concatenated_metrics(logs))
        return self.replace(key=key, value_function=vf, policy=policy), diagnostic_logs | final_logs

    def update_prepared(self, data: Rollout) -> tuple[Self, LogDict]:
        self, logs = self._update_prepared_inner(data)
        return self, logs

    def update(
        self,
        data: Rollout,
        dones: Float[np.ndarray, "task 1"],
        next_obs: Float[Observation, " task"] | None = None,
    ) -> tuple[Self, LogDict]:
        del dones
        assert next_obs is not None
        data = self._prepare_rollout(data, next_obs)
        return self.update_prepared(data)

    def train_stage(
        self,
        config: RFTPPOStageTrainingConfig,
        envs: GymVectorEnv,
        env_config: EnvConfig,
        *,
        seed: int,
        stage_number: int,
        track: bool = False,
        checkpoint_fn: Callable[[Self, int], None] | None = None,
        replay_merge_fn: Callable[[Rollout], tuple[Rollout, LogDict]] | None = None,
        rollout_observer_fn: Callable[[Rollout], None] | None = None,
    ) -> tuple[Self, LogDict]:
        """Run online PPO fine-tuning on a single task stage."""
        obs, _ = envs.reset()
        obs = np.asarray(obs)
        num_envs = int(getattr(envs, "num_envs", obs.shape[0]))
        if envs.autoreset_mode != AutoresetMode.SAME_STEP:
            envs.autoreset_mode = AutoresetMode.SAME_STEP

        rollout_buffer = MultiTaskRolloutBuffer(
            int(config.rollout_steps),
            num_envs,
            env_config.observation_space,
            env_config.action_space,
            seed=seed + stage_number,
        )
        episode_returns: list[float] = []
        episode_lengths: list[float] = []
        stage_env_steps = 0
        update_count = 0
        next_save_step = int(config.save_frequency) if config.save_frequency > 0 else 0
        start_time = time.time()
        sample_time_accum = 0.0
        update_time_accum = 0.0
        merge_time_accum = 0.0
        logs: LogDict = {}

        while stage_env_steps < int(config.total_steps):
            sample_start = time.time()
            self, actions, aux_policy_outs = self.sample_action_and_aux(obs)
            next_obs, rewards, terminations, truncations, infos = envs.step(actions)
            sample_time_accum += time.time() - sample_start
            next_obs = np.asarray(next_obs)
            dones = np.logical_or(terminations, truncations)

            rollout_buffer.add(
                obs,
                actions,
                rewards,
                dones,
                value=aux_policy_outs.get("value"),
                log_prob=aux_policy_outs.get("log_prob"),
                mean=aux_policy_outs.get("mean"),
                std=aux_policy_outs.get("std"),
            )
            obs = next_obs
            stage_env_steps += num_envs

            if np.any(dones) and "final_info" in infos:
                episode = infos["final_info"].get("episode", {})
                returns = np.asarray(episode.get("r", []), dtype=np.float32).reshape(-1)
                lengths = np.asarray(episode.get("l", []), dtype=np.float32).reshape(-1)
                if returns.size:
                    episode_returns.extend(float(value) for value in returns[np.isfinite(returns)])
                if lengths.size:
                    episode_lengths.extend(float(value) for value in lengths[np.isfinite(lengths)])

            if rollout_buffer.ready:
                current_rollout = self._prepare_rollout(rollout_buffer.get(), next_obs)
                if rollout_observer_fn is not None:
                    rollout_observer_fn(current_rollout)
                merge_start = time.time()
                replay_logs = {}
                train_rollout = current_rollout
                if replay_merge_fn is not None:
                    train_rollout, replay_logs = replay_merge_fn(current_rollout)
                merge_seconds = time.time() - merge_start
                merge_time_accum += merge_seconds
                update_start = time.time()
                self, update_logs = self.update_prepared(train_rollout)
                update_seconds = time.time() - update_start
                update_time_accum += update_seconds
                rollout_buffer.reset()
                update_count += 1
                logs = dict(update_logs)
                logs.update(replay_logs)
                logs["rft/update_count"] = float(update_count)
                logs["time/update_seconds"] = float(update_seconds)
                logs["time/replay_merge_seconds"] = float(merge_seconds)

            should_log = (
                config.log_frequency > 0
                and stage_env_steps % int(config.log_frequency) < num_envs
            )
            if should_log:
                elapsed = max(time.time() - start_time, 1e-6)
                valid_steps = max(1, stage_env_steps)
                log_payload = {
                    "rft/stage": float(stage_number),
                    "rft/stage_env_steps": float(stage_env_steps),
                    "charts/SPS": float(stage_env_steps / elapsed),
                    "charts/mean_episodic_return": (
                        float(np.mean(episode_returns[-20:]))
                        if episode_returns
                        else 0.0
                    ),
                    "charts/mean_episodic_length": (
                        float(np.mean(episode_lengths[-20:]))
                        if episode_lengths
                        else 0.0
                    ),
                    "time/sample_seconds": float(sample_time_accum),
                    "time/transfer_seconds": 0.0,
                    "time/update_seconds": float(update_time_accum),
                    "time/replay_merge_seconds": float(merge_time_accum),
                    "time/sample_seconds_per_item": float(sample_time_accum / valid_steps),
                    "time/transfer_seconds_per_item": 0.0,
                    "time/update_seconds_per_item": float(update_time_accum / valid_steps),
                }
                log_payload.update(logs)
                print(
                    f"[RFT PPO] stage={stage_number}, "
                    f"steps={stage_env_steps}/{config.total_steps}, "
                    f"updates={update_count}, "
                    f"return={log_payload['charts/mean_episodic_return']:.3f}, "
                    f"SPS={log_payload['charts/SPS']:.1f}, "
                    f"sample={sample_time_accum:.3f}s, "
                    f"merge={merge_time_accum:.3f}s, "
                    f"update={update_time_accum:.3f}s"
                )
                if track:
                    wandb_log(
                        log_payload,
                        step=(stage_number - 1) * int(config.total_steps) + stage_env_steps,
                    )
                sample_time_accum = 0.0
                update_time_accum = 0.0
                merge_time_accum = 0.0

            if (
                checkpoint_fn is not None
                and next_save_step > 0
                and stage_env_steps >= next_save_step
            ):
                checkpoint_fn(self, stage_env_steps)
                next_save_step += int(config.save_frequency)

        if checkpoint_fn is not None:
            checkpoint_fn(self, int(config.total_steps))

        final_logs = {
            "rft/stage_env_steps": float(stage_env_steps),
            "rft/update_count": float(update_count),
            "charts/mean_episodic_return": (
                float(np.mean(episode_returns[-20:])) if episode_returns else 0.0
            ),
            "charts/mean_episodic_length": (
                float(np.mean(episode_lengths[-20:])) if episode_lengths else 0.0
            ),
        }
        return self, final_logs
