"""On-policy continual policy distillation with DAgger-style supervision."""

from dataclasses import dataclass, field
from functools import partial
from typing import Literal, Self, override

import distrax
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax import struct
from flax.training.train_state import TrainState
from jaxtyping import Array, PRNGKeyArray

from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.config.networks import ContinuousActionPolicyConfig
from metaworld_algorithms.config.nn import VanillaNetworkConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.rl import AlgorithmConfig, OnPolicyTrainingConfig
from metaworld_algorithms.rl.networks import ContinuousActionPolicy
from metaworld_algorithms.types import (
    Action,
    AuxPolicyOutputs,
    CheckpointMetadata,
    GymVectorEnv,
    LogDict,
    Observation,
    ReplayBufferCheckpoint,
)

from .base import OnPolicyAlgorithm


DistillationLoss = Literal["mse", "kl", "reverse_kl"]
TaskConditioning = Literal["none", "one_hot", "te"]


@jax.jit
def _sample_policy_action(
    policy: TrainState,
    observation: Array,
    key: PRNGKeyArray,
) -> tuple[Array, PRNGKeyArray]:
    key, action_key = jax.random.split(key)
    dist = policy.apply_fn(policy.params, observation)
    return jnp.clip(dist.sample(seed=action_key), -1.0, 1.0), key


@jax.jit
def _sample_policy_action_and_aux(
    policy: TrainState,
    observation: Array,
    key: PRNGKeyArray,
) -> tuple[Array, Array, Array, Array, PRNGKeyArray]:
    key, action_key = jax.random.split(key)
    dist = policy.apply_fn(policy.params, observation)
    action, log_prob = dist.sample_and_log_prob(seed=action_key)
    return (
        jnp.clip(action, -1.0, 1.0),
        log_prob,
        dist.mode(),
        dist.stddev(),
        key,
    )


@jax.jit
def _eval_policy_action(policy: TrainState, observation: Array) -> Array:
    dist = policy.apply_fn(policy.params, observation)
    return jnp.clip(dist.mode(), -1.0, 1.0)


def _diag_gaussian_kl(
    p_mean: Array,
    p_std: Array,
    q_mean: Array,
    q_std: Array,
    min_std: float,
) -> Array:
    p_std = jnp.maximum(p_std, min_std)
    q_std = jnp.maximum(q_std, min_std)
    per_dim = (
        jnp.log(q_std / p_std)
        + (jnp.square(p_std) + jnp.square(p_mean - q_mean))
        / (2.0 * jnp.square(q_std))
        - 0.5
    )
    return jnp.mean(jnp.sum(per_dim, axis=-1))


@partial(
    jax.jit,
    static_argnames=("batch_size", "num_epochs", "loss_type", "min_std"),
)
def _distill_epochs(
    state: TrainState,
    key: PRNGKeyArray,
    observations: Array,
    teacher_means: Array,
    teacher_stds: Array,
    *,
    batch_size: int,
    num_epochs: int,
    loss_type: DistillationLoss,
    min_std: float,
) -> tuple[TrainState, PRNGKeyArray, dict[str, Array]]:
    num_samples = observations.shape[0]
    num_batches = max(1, (num_samples + batch_size - 1) // batch_size)
    padded_size = num_batches * batch_size
    padding = padded_size - num_samples

    def update_step(
        current_state: TrainState,
        batch: tuple[Array, Array, Array],
    ) -> tuple[TrainState, dict[str, Array]]:
        batch_obs, batch_teacher_mean, batch_teacher_std = batch

        def loss_fn(params):
            student_dist: distrax.Distribution = current_state.apply_fn(
                params,
                batch_obs,
            )
            student_mean = student_dist.mode()
            student_std = student_dist.stddev()
            mse = jnp.mean(jnp.square(student_mean - batch_teacher_mean))
            forward_kl = _diag_gaussian_kl(
                batch_teacher_mean,
                batch_teacher_std,
                student_mean,
                student_std,
                min_std,
            )
            reverse_kl = _diag_gaussian_kl(
                student_mean,
                student_std,
                batch_teacher_mean,
                batch_teacher_std,
                min_std,
            )
            if loss_type == "mse":
                loss = mse
            elif loss_type == "kl":
                loss = forward_kl
            else:
                loss = reverse_kl
            return loss, {
                "losses/total": loss,
                "losses/mse": mse,
                "losses/kl": forward_kl,
                "losses/reverse_kl": reverse_kl,
            }

        (_, metrics), grads = jax.value_and_grad(
            loss_fn,
            has_aux=True,
        )(current_state.params)
        return current_state.apply_gradients(grads=grads), metrics

    def train_epoch(
        carry: tuple[TrainState, PRNGKeyArray],
        unused,
    ):
        del unused
        current_state, current_key = carry
        current_key, permutation_key = jax.random.split(current_key)
        permutation = jax.random.permutation(permutation_key, num_samples)
        if padding > 0:
            repeats = (padding + num_samples - 1) // num_samples
            padding_indices = jnp.tile(permutation, repeats)[:padding]
            permutation = jnp.concatenate([permutation, padding_indices], axis=0)
        minibatch_indices = permutation.reshape(num_batches, batch_size)
        batches = (
            observations[minibatch_indices],
            teacher_means[minibatch_indices],
            teacher_stds[minibatch_indices],
        )
        current_state, metrics = jax.lax.scan(
            update_step,
            current_state,
            batches,
        )
        return (current_state, current_key), metrics

    (state, key), metrics = jax.lax.scan(
        train_epoch,
        (state, key),
        xs=None,
        length=num_epochs,
    )
    return state, key, jax.tree.map(jnp.mean, metrics)


@dataclass(frozen=True)
class CPDDAggerConfig(AlgorithmConfig):
    policy_config: ContinuousActionPolicyConfig = ContinuousActionPolicyConfig(
        network_config=VanillaNetworkConfig(
            width=512,
            depth=4,
            optimizer=OptimizerConfig(lr=1e-4, max_grad_norm=1.0),
        ),
        squash_tanh=False,
    )
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    max_grad_norm: float | None = 1.0
    loss_type: DistillationLoss = "mse"
    num_epochs: int = 3
    task_conditioning: TaskConditioning = "one_hot"
    task_context_dim: int = 45
    min_std: float = 1e-4


class CPDDAgger(OnPolicyAlgorithm[CPDDAggerConfig]):
    """Student policy updated from teacher labels on student-visited states."""

    policy: TrainState
    key: PRNGKeyArray
    config: CPDDAggerConfig = struct.field(pytree_node=False)
    gamma: float = struct.field(pytree_node=False)
    num_tasks: int = struct.field(pytree_node=False)
    eval_task_contexts: Array | None = None
    stats: dict = field(default_factory=lambda: {"step": 0})

    @staticmethod
    @override
    def initialize(
        config: CPDDAggerConfig,
        env_config: EnvConfig,
        seed: int = 1,
    ) -> "CPDDAgger":
        if not isinstance(env_config.observation_space, gym.spaces.Box):
            raise TypeError("CPDDAgger requires a continuous observation space")
        if not isinstance(env_config.action_space, gym.spaces.Box):
            raise TypeError("CPDDAgger requires a continuous action space")
        if config.loss_type not in ("mse", "kl", "reverse_kl"):
            raise ValueError(f"Unsupported distillation loss: {config.loss_type}")
        if config.task_conditioning == "none" and config.task_context_dim != 0:
            raise ValueError("task_context_dim must be 0 when task_conditioning='none'")
        if config.task_conditioning != "none" and config.task_context_dim <= 0:
            raise ValueError("Conditioned policies require task_context_dim > 0")

        master_key = jax.random.PRNGKey(seed)
        key, init_key = jax.random.split(master_key)
        input_dim = env_config.observation_space.shape[-1] + config.task_context_dim
        dummy_obs = jnp.zeros((1, input_dim), dtype=jnp.float32)
        policy_net = ContinuousActionPolicy(
            action_dim=int(np.prod(env_config.action_space.shape)),
            config=config.policy_config,
        )

        transforms = []
        if config.max_grad_norm is not None:
            transforms.append(optax.clip_by_global_norm(config.max_grad_norm))
        transforms.append(
            optax.adamw(
                learning_rate=config.learning_rate,
                weight_decay=config.weight_decay,
            )
        )
        optimizer = optax.chain(*transforms)
        policy = TrainState.create(
            apply_fn=policy_net.apply,
            params=policy_net.init(init_key, dummy_obs),
            tx=optimizer,
        )
        return CPDDAgger(
            policy=policy,
            key=key,
            config=config,
            gamma=config.gamma,
            num_tasks=config.num_tasks,
            eval_task_contexts=None,
        )

    def set_eval_task_contexts(self, contexts: Array | None) -> "CPDDAgger":
        if contexts is not None:
            contexts = jnp.asarray(contexts, dtype=jnp.float32)
        return self.replace(eval_task_contexts=contexts)

    def _condition_eval_observations(self, observations: Observation) -> Array:
        observations = jnp.asarray(observations, dtype=jnp.float32)
        if self.config.task_conditioning == "none":
            return observations
        if self.eval_task_contexts is None:
            raise ValueError("Evaluation task contexts were not set")
        if observations.shape[0] != self.eval_task_contexts.shape[0]:
            raise ValueError(
                "Observation/task-context batch mismatch: "
                f"{observations.shape[0]} != {self.eval_task_contexts.shape[0]}"
            )
        return jnp.concatenate([observations, self.eval_task_contexts], axis=-1)

    @override
    def sample_action(self, observation: Observation) -> tuple[Self, Action]:
        action, key = _sample_policy_action(
            self.policy,
            jnp.asarray(observation, dtype=jnp.float32),
            self.key,
        )
        return self.replace(key=key), np.asarray(jax.device_get(action))

    @override
    def sample_action_and_aux(
        self,
        observation: Observation,
    ) -> tuple[Self, Action, AuxPolicyOutputs]:
        action, log_prob, mean, std, key = _sample_policy_action_and_aux(
            self.policy,
            jnp.asarray(observation, dtype=jnp.float32),
            self.key,
        )
        action, log_prob, mean, std = jax.device_get(
            (action, log_prob, mean, std)
        )
        return self.replace(key=key), np.asarray(action), {
            "log_prob": log_prob,
            "mean": mean,
            "std": std,
        }

    @override
    def eval_action(self, observations: Observation) -> Action:
        conditioned = self._condition_eval_observations(observations)
        return np.asarray(
            jax.device_get(_eval_policy_action(self.policy, conditioned))
        )

    def distill_update(
        self,
        dataset: dict[str, Array],
        batch_size: int,
        wandb_enabled: bool = False,
    ) -> tuple["CPDDAgger", LogDict]:
        del wandb_enabled
        observations = jnp.asarray(dataset["observations"], dtype=jnp.float32)
        teacher_means = jnp.asarray(dataset["teacher_means"], dtype=jnp.float32)
        teacher_stds = jnp.asarray(dataset["teacher_stds"], dtype=jnp.float32)
        if observations.ndim != 2:
            raise ValueError(
                f"CPDDAgger expects flat observations [N,D], got {observations.shape}"
            )
        if len(observations) == 0:
            raise ValueError("Cannot update CPDDAgger with an empty dataset")

        num_batches = max(1, int(np.ceil(len(observations) / batch_size)))
        state, key, metrics = _distill_epochs(
            self.policy,
            self.key,
            observations,
            teacher_means,
            teacher_stds,
            batch_size=batch_size,
            num_epochs=self.config.num_epochs,
            loss_type=self.config.loss_type,
            min_std=self.config.min_std,
        )
        logs = jax.tree.map(float, metrics)
        updates = self.config.num_epochs * num_batches
        stats = dict(self.stats)
        stats["step"] = stats.get("step", 0) + updates
        stats["gradient_steps"] = stats.get("gradient_steps", 0) + updates
        return self.replace(policy=state, key=key, stats=stats), logs

    @override
    def update(
        self,
        data,
        dones=None,
        next_obs=None,
    ) -> tuple[Self, LogDict]:
        del dones, next_obs
        if not isinstance(data, dict):
            raise TypeError("CPDDAgger.update expects a distillation dataset dict")
        return self.distill_update(data, batch_size=len(data["observations"]))

    @override
    def get_num_params(self) -> dict[str, int]:
        return {
            "policy": sum(
                leaf.size for leaf in jax.tree_util.tree_leaves(self.policy.params)
            )
        }

    @override
    def train(
        self,
        config: OnPolicyTrainingConfig,
        envs: GymVectorEnv,
        env_config: EnvConfig,
        run_timestamp: str | None = None,
        seed: int = 1,
        track: bool = True,
        checkpoint_manager: ocp.CheckpointManager | None = None,
        checkpoint_metadata: CheckpointMetadata | None = None,
        buffer_checkpoint: ReplayBufferCheckpoint | None = None,
    ) -> Self:
        del (
            config,
            envs,
            env_config,
            run_timestamp,
            seed,
            track,
            checkpoint_manager,
            checkpoint_metadata,
            buffer_checkpoint,
        )
        raise NotImplementedError(
            "Use train_student_dagger.Run; it coordinates teachers and environments."
        )
