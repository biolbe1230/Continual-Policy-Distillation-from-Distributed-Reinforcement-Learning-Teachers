"""Continual DAgger distillation with a dynamically expandable MoE policy."""

from collections.abc import Callable
import dataclasses
from dataclasses import dataclass, field
from functools import partial
import time
from typing import Any, Literal
from typing_extensions import Self
from typing_extensions import override

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax import struct
from flax.core import FrozenDict, freeze, unfreeze
from flax.training.train_state import TrainState
from flax.traverse_util import flatten_dict, unflatten_dict
from jaxtyping import Array, PRNGKeyArray

from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.config.networks import SeqTransformerPolicyConfig
from metaworld_algorithms.config.nn import SwitchTransformerBlockConfig
from metaworld_algorithms.config.rl import AlgorithmConfig, OnPolicyTrainingConfig
from metaworld_algorithms.monitoring.utils import log
from metaworld_algorithms.rl.networks import SeqTransformerPolicy
from metaworld_algorithms.types import (
    Action,
    AuxPolicyOutputs,
    CheckpointMetadata,
    GymVectorEnv,
    LogDict,
    Observation,
    ReplayBufferCheckpoint,
)

from .base import Algorithm, OnPolicyAlgorithm


DistillationLoss = Literal["mse", "kl", "reverse_kl"]
MaskMode = Literal[
    "all",
    "new_experts",
    "freeze_old_experts",
    "freeze_router",
]


@dataclass(frozen=True)
class CPDDAggerTrainingConfig(OnPolicyTrainingConfig):
    """One-stage online distillation training settings.

    ``total_steps`` counts transitions across all current tasks.
    ``rollout_steps`` is the number of transitions collected per task before
    each update. When ``student_behavior`` is true, rollouts are sampled only
    from the student policy and the teacher is used only as a state-wise grader.
    """

    batch_size: int = 512
    replay_fraction: float = 0.5
    current_stage_replay_fraction: float = 0.2
    teacher_beta_start: float = 1.0
    teacher_beta_end: float = 0.05
    evaluation_interval: int = 1
    expansion_warmup_iterations: int = 1
    student_behavior: bool = False
    checkpoint_interval_steps: int = 0
    log_interval_steps: int = 0


@dataclass
class DAggerStageContext:
    """Runtime dependencies for one continual-learning stage."""

    task_names: list[str]
    seen_tasks: list[str]
    teachers: dict[str, Algorithm]
    teacher_baselines: dict[str, float]
    replay_buffer: Any
    stage_index: int
    total_stages: int
    step_offset: int
    evaluation_fn: Callable[
        ["CPDDAgger", list[str]],
        tuple["CPDDAgger", float, dict[str, float]],
    ]
    checkpoint_fn: Callable[["CPDDAgger", float], None] | None = None


def _policy_distribution(
    policy: TrainState,
    observations: Array,
    deterministic: bool = True,
):
    return policy.apply_fn(
        policy.params,
        observations[:, None, :],
        deterministic=deterministic,
    )


@jax.jit
def _sample_policy_action(
    policy: TrainState,
    observations: Array,
    key: PRNGKeyArray,
) -> tuple[Array, PRNGKeyArray]:
    key, action_key = jax.random.split(key)
    distribution, _ = _policy_distribution(policy, observations)
    action = distribution.sample(seed=action_key)
    return jnp.clip(action, -1.0, 1.0), key


@jax.jit
def _sample_policy_action_and_aux(
    policy: TrainState,
    observations: Array,
    key: PRNGKeyArray,
) -> tuple[Array, Array, Array, Array, PRNGKeyArray]:
    key, action_key = jax.random.split(key)
    distribution, _ = _policy_distribution(policy, observations)
    action, log_prob = distribution.sample_and_log_prob(seed=action_key)
    return (
        jnp.clip(action, -1.0, 1.0),
        log_prob,
        distribution.mode(),
        distribution.stddev(),
        key,
    )


@jax.jit
def _eval_policy_action(policy: TrainState, observations: Array) -> Array:
    distribution, _ = _policy_distribution(policy, observations)
    return jnp.clip(distribution.mode(), -1.0, 1.0)


@jax.jit
def _teacher_label_and_action(
    policy: TrainState,
    observations: Array,
    key: PRNGKeyArray,
) -> tuple[Array, Array, Array, PRNGKeyArray]:
    key, action_key = jax.random.split(key)
    distribution = policy.apply_fn(policy.params, observations)
    action = distribution.sample(seed=action_key)
    return (
        jnp.clip(action, -1.0, 1.0),
        distribution.mode(),
        distribution.stddev(),
        key,
    )


@jax.jit
def _teacher_label(
    policy: TrainState,
    observations: Array,
) -> tuple[Array, Array]:
    distribution = policy.apply_fn(policy.params, observations)
    return distribution.mode(), distribution.stddev()


def _diag_gaussian_kl(
    p_mean: Array,
    p_std: Array,
    q_mean: Array,
    q_std: Array,
    min_std: float,
) -> Array:
    p_std = jnp.maximum(p_std, min_std)
    q_std = jnp.maximum(q_std, min_std)
    per_dimension = (
        jnp.log(q_std / p_std)
        + (jnp.square(p_std) + jnp.square(p_mean - q_mean))
        / (2.0 * jnp.square(q_std))
        - 0.5
    )
    return jnp.mean(jnp.sum(per_dimension, axis=-1))


@partial(
    jax.jit,
    static_argnames=(
        "batch_size",
        "num_epochs",
        "loss_type",
        "min_std",
        "num_experts",
    ),
)
def _distill_epochs(
    state: TrainState,
    key: PRNGKeyArray,
    observations: Array,
    teacher_means: Array,
    teacher_stds: Array,
    reference_means: Array,
    reference_stds: Array,
    reference_params: FrozenDict | dict,
    parameter_mask: FrozenDict | dict,
    *,
    batch_size: int,
    num_epochs: int,
    loss_type: DistillationLoss,
    min_std: float,
    aux_loss_coefficient: float,
    reference_kl_coefficient: float,
    parameter_l2_coefficient: float,
    num_experts: int,
) -> tuple[
    TrainState,
    PRNGKeyArray,
    dict[str, Array],
    Array,
    Array,
]:
    num_samples = observations.shape[0]
    num_batches = max(1, (num_samples + batch_size - 1) // batch_size)
    padded_size = num_batches * batch_size
    padding = padded_size - num_samples

    def update_step(
        current_state: TrainState,
        batch: tuple[Array, Array, Array],
    ):
        (
            batch_observations,
            batch_teacher_means,
            batch_teacher_stds,
            batch_reference_means,
            batch_reference_stds,
        ) = batch

        def loss_fn(params):
            student_distribution, aux = current_state.apply_fn(
                params,
                batch_observations[:, None, :],
                deterministic=True,
            )
            student_mean = student_distribution.mode()
            student_std = student_distribution.stddev()
            mse = jnp.mean(jnp.square(student_mean - batch_teacher_means))
            forward_kl = _diag_gaussian_kl(
                batch_teacher_means,
                batch_teacher_stds,
                student_mean,
                student_std,
                min_std,
            )
            reverse_kl = _diag_gaussian_kl(
                student_mean,
                student_std,
                batch_teacher_means,
                batch_teacher_stds,
                min_std,
            )
            if loss_type == "mse":
                imitation_loss = mse
            elif loss_type == "kl":
                imitation_loss = forward_kl
            else:
                imitation_loss = reverse_kl

            reference_kl = _diag_gaussian_kl(
                student_mean,
                student_std,
                batch_reference_means,
                batch_reference_stds,
                min_std,
            )
            sq_tree = jax.tree.map(
                lambda value, reference: jnp.sum(jnp.square(value - reference)),
                params,
                reference_params,
            )
            count_tree = jax.tree.map(lambda value: value.size, params)
            sq_norm = jax.tree_util.tree_reduce(
                lambda total, value: total + value,
                sq_tree,
                initializer=jnp.asarray(0.0),
            )
            leaf_count = jax.tree_util.tree_reduce(
                lambda total, value: total + value,
                count_tree,
                initializer=0,
            )
            parameter_l2 = sq_norm / jnp.maximum(jnp.asarray(leaf_count), 1)

            auxiliary_loss = jnp.asarray(aux.get("aux_loss", 0.0))
            total_loss = (
                imitation_loss
                + aux_loss_coefficient * auxiliary_loss
                + reference_kl_coefficient * reference_kl
                + parameter_l2_coefficient * parameter_l2
            )
            assignments = aux["expert_assignments"]
            weights = aux["expert_weights"]
            assignment_counts = jnp.sum(
                jax.nn.one_hot(assignments, num_experts),
                axis=(1, 2, 3),
            )
            assignment_weights = jnp.sum(
                jax.nn.one_hot(assignments, num_experts)
                * weights[..., None],
                axis=(1, 2, 3),
            )
            metrics = {
                "losses/total": total_loss,
                "losses/imitation": imitation_loss,
                "losses/mse": mse,
                "losses/kl": forward_kl,
                "losses/reverse_kl": reverse_kl,
                "losses/reference_kl": reference_kl,
                "losses/parameter_l2": parameter_l2,
                "losses/moe_aux": auxiliary_loss,
            }
            return total_loss, (
                metrics,
                assignment_counts,
                assignment_weights,
            )

        (_, outputs), gradients = jax.value_and_grad(
            loss_fn,
            has_aux=True,
        )(current_state.params)
        gradients = jax.tree.map(
            lambda gradient, mask: gradient * mask,
            gradients,
            parameter_mask,
        )
        # Mask both gradients and optimizer-produced updates. Masking only the
        # gradients is insufficient for Adam because existing momentum can
        # continue moving a supposedly frozen parameter.
        updates, optimizer_state = current_state.tx.update(
            gradients,
            current_state.opt_state,
            current_state.params,
        )
        updates = jax.tree.map(
            lambda update, mask: update * mask,
            updates,
            parameter_mask,
        )
        parameters = optax.apply_updates(current_state.params, updates)
        current_state = current_state.replace(
            step=current_state.step + 1,
            params=parameters,
            opt_state=optimizer_state,
        )
        metrics, assignment_counts, assignment_weights = outputs
        return current_state, (
            metrics,
            assignment_counts,
            assignment_weights,
        )

    def train_epoch(
        carry: tuple[TrainState, PRNGKeyArray],
        unused,
    ):
        del unused
        current_state, current_key = carry
        current_key, permutation_key = jax.random.split(current_key)
        permutation = jax.random.permutation(permutation_key, num_samples)
        if padding:
            repeats = (padding + num_samples - 1) // num_samples
            padding_indices = jnp.tile(permutation, repeats)[:padding]
            permutation = jnp.concatenate([permutation, padding_indices])
        indices = permutation.reshape(num_batches, batch_size)
        batches = (
            observations[indices],
            teacher_means[indices],
            teacher_stds[indices],
            reference_means[indices],
            reference_stds[indices],
        )
        current_state, outputs = jax.lax.scan(
            update_step,
            current_state,
            batches,
        )
        return (current_state, current_key), outputs

    (state, key), outputs = jax.lax.scan(
        train_epoch,
        (state, key),
        xs=None,
        length=num_epochs,
    )
    metrics, assignment_counts, assignment_weights = outputs
    metrics = jax.tree.map(jnp.mean, metrics)
    assignment_counts = jnp.sum(assignment_counts, axis=(0, 1))
    assignment_weights = jnp.sum(assignment_weights, axis=(0, 1))
    return state, key, metrics, assignment_counts, assignment_weights


def _distill_step_loss(
    apply_fn,
    params,
    observations: Array,
    teacher_means: Array,
    teacher_stds: Array,
    reference_means: Array,
    reference_stds: Array,
    reference_params: FrozenDict | dict,
    *,
    loss_type: DistillationLoss,
    min_std: float,
    aux_loss_coefficient: float,
    reference_kl_coefficient: float,
    parameter_l2_coefficient: float,
    num_experts: int,
):
    student_distribution, aux = apply_fn(
        params,
        observations[:, None, :],
        deterministic=True,
    )
    student_mean = student_distribution.mode()
    student_std = student_distribution.stddev()
    mse = jnp.mean(jnp.square(student_mean - teacher_means))
    forward_kl = _diag_gaussian_kl(
        teacher_means,
        teacher_stds,
        student_mean,
        student_std,
        min_std,
    )
    reverse_kl = _diag_gaussian_kl(
        student_mean,
        student_std,
        teacher_means,
        teacher_stds,
        min_std,
    )
    if loss_type == "mse":
        imitation_loss = mse
    elif loss_type == "kl":
        imitation_loss = forward_kl
    else:
        imitation_loss = reverse_kl

    reference_kl = _diag_gaussian_kl(
        student_mean,
        student_std,
        reference_means,
        reference_stds,
        min_std,
    )
    sq_tree = jax.tree.map(
        lambda value, reference: jnp.sum(jnp.square(value - reference)),
        params,
        reference_params,
    )
    count_tree = jax.tree.map(lambda value: value.size, params)
    sq_norm = jax.tree_util.tree_reduce(
        lambda total, value: total + value,
        sq_tree,
        initializer=jnp.asarray(0.0),
    )
    leaf_count = jax.tree_util.tree_reduce(
        lambda total, value: total + value,
        count_tree,
        initializer=0,
    )
    parameter_l2 = sq_norm / jnp.maximum(jnp.asarray(leaf_count), 1)

    auxiliary_loss = jnp.asarray(aux.get("aux_loss", 0.0))
    total_loss = (
        imitation_loss
        + aux_loss_coefficient * auxiliary_loss
        + reference_kl_coefficient * reference_kl
        + parameter_l2_coefficient * parameter_l2
    )
    assignments = aux["expert_assignments"]
    weights = aux["expert_weights"]
    assignment_counts = jnp.sum(
        jax.nn.one_hot(assignments, num_experts),
        axis=(1, 2, 3),
    )
    assignment_weights = jnp.sum(
        jax.nn.one_hot(assignments, num_experts) * weights[..., None],
        axis=(1, 2, 3),
    )
    metrics = {
        "losses/total": total_loss,
        "losses/imitation": imitation_loss,
        "losses/mse": mse,
        "losses/kl": forward_kl,
        "losses/reverse_kl": reverse_kl,
        "losses/reference_kl": reference_kl,
        "losses/parameter_l2": parameter_l2,
        "losses/moe_aux": auxiliary_loss,
    }
    return total_loss, metrics, assignment_counts, assignment_weights


def _shard_batch(array: Array, num_devices: int) -> Array:
    array = jnp.asarray(array)
    per_device = array.shape[0] // num_devices
    return jnp.reshape(array, (num_devices, per_device, *array.shape[1:]))


def _first_replica(tree):
    return jax.tree.map(lambda value: value[0], tree)


def _distill_epochs_data_parallel(
    state: TrainState,
    key: PRNGKeyArray,
    observations: Array,
    teacher_means: Array,
    teacher_stds: Array,
    reference_means: Array,
    reference_stds: Array,
    reference_params: FrozenDict | dict,
    parameter_mask: FrozenDict | dict,
    *,
    batch_size: int,
    num_epochs: int,
    loss_type: DistillationLoss,
    min_std: float,
    aux_loss_coefficient: float,
    reference_kl_coefficient: float,
    parameter_l2_coefficient: float,
    num_experts: int,
    num_devices: int,
) -> tuple[
    TrainState,
    PRNGKeyArray,
    dict[str, Array],
    Array,
    Array,
]:
    num_devices = max(1, int(num_devices))
    if num_devices <= 1 or batch_size % num_devices != 0:
        return _distill_epochs(
            state,
            key,
            observations,
            teacher_means,
            teacher_stds,
            reference_means,
            reference_stds,
            reference_params,
            parameter_mask,
            batch_size=batch_size,
            num_epochs=num_epochs,
            loss_type=loss_type,
            min_std=min_std,
            aux_loss_coefficient=aux_loss_coefficient,
            reference_kl_coefficient=reference_kl_coefficient,
            parameter_l2_coefficient=parameter_l2_coefficient,
            num_experts=num_experts,
        )

    observations = jnp.asarray(observations)
    teacher_means = jnp.asarray(teacher_means)
    teacher_stds = jnp.asarray(teacher_stds)
    reference_means = jnp.asarray(reference_means)
    reference_stds = jnp.asarray(reference_stds)
    num_samples = observations.shape[0]
    num_batches = max(1, (num_samples + batch_size - 1) // batch_size)
    padded_size = num_batches * batch_size
    padding = padded_size - num_samples

    replicated_state = jax.device_put_replicated(
        state,
        jax.local_devices()[:num_devices],
    )
    replicated_reference_params = jax.device_put_replicated(
        reference_params,
        jax.local_devices()[:num_devices],
    )
    replicated_mask = jax.device_put_replicated(
        parameter_mask,
        jax.local_devices()[:num_devices],
    )
    metric_history = []
    assignment_counts_total = None
    assignment_weights_total = None

    @partial(jax.pmap, axis_name="devices")
    def parallel_update_step(
        current_state: TrainState,
        batch: dict[str, Array],
        batch_reference_params: FrozenDict | dict,
        batch_parameter_mask: FrozenDict | dict,
    ) -> tuple[TrainState, dict[str, Array], Array, Array]:
        def loss_fn(params):
            loss, metrics, assignment_counts, assignment_weights = (
                _distill_step_loss(
                    current_state.apply_fn,
                    params,
                    batch["observations"],
                    batch["teacher_means"],
                    batch["teacher_stds"],
                    batch["reference_means"],
                    batch["reference_stds"],
                    batch_reference_params,
                    loss_type=loss_type,
                    min_std=min_std,
                    aux_loss_coefficient=aux_loss_coefficient,
                    reference_kl_coefficient=reference_kl_coefficient,
                    parameter_l2_coefficient=parameter_l2_coefficient,
                    num_experts=num_experts,
                )
            )
            return loss, (metrics, assignment_counts, assignment_weights)

        (_, outputs), gradients = jax.value_and_grad(
            loss_fn,
            has_aux=True,
        )(current_state.params)
        gradients = jax.lax.pmean(gradients, axis_name="devices")
        gradients = jax.tree.map(
            lambda gradient, mask: gradient * mask,
            gradients,
            batch_parameter_mask,
        )
        updates, optimizer_state = current_state.tx.update(
            gradients,
            current_state.opt_state,
            current_state.params,
        )
        updates = jax.tree.map(
            lambda update, mask: update * mask,
            updates,
            batch_parameter_mask,
        )
        parameters = optax.apply_updates(current_state.params, updates)
        current_state = current_state.replace(
            step=current_state.step + 1,
            params=parameters,
            opt_state=optimizer_state,
        )
        metrics, assignment_counts, assignment_weights = outputs
        metrics = jax.lax.pmean(metrics, axis_name="devices")
        assignment_counts = jax.lax.psum(
            assignment_counts,
            axis_name="devices",
        )
        assignment_weights = jax.lax.psum(
            assignment_weights,
            axis_name="devices",
        )
        return current_state, metrics, assignment_counts, assignment_weights

    for _ in range(num_epochs):
        key, permutation_key = jax.random.split(key)
        permutation = jax.random.permutation(permutation_key, num_samples)
        if padding:
            repeats = (padding + num_samples - 1) // num_samples
            padding_indices = jnp.tile(permutation, repeats)[:padding]
            permutation = jnp.concatenate([permutation, padding_indices])
        indices = permutation.reshape(num_batches, batch_size)

        for batch_indices in indices:
            batch = {
                "observations": _shard_batch(
                    observations[batch_indices],
                    num_devices,
                ),
                "teacher_means": _shard_batch(
                    teacher_means[batch_indices],
                    num_devices,
                ),
                "teacher_stds": _shard_batch(
                    teacher_stds[batch_indices],
                    num_devices,
                ),
                "reference_means": _shard_batch(
                    reference_means[batch_indices],
                    num_devices,
                ),
                "reference_stds": _shard_batch(
                    reference_stds[batch_indices],
                    num_devices,
                ),
            }
            replicated_state, metrics, counts, weights = parallel_update_step(
                replicated_state,
                batch,
                replicated_reference_params,
                replicated_mask,
            )
            metrics = _first_replica(metrics)
            counts = _first_replica(counts)
            weights = _first_replica(weights)
            metric_history.append(metrics)
            assignment_counts_total = (
                counts
                if assignment_counts_total is None
                else assignment_counts_total + counts
            )
            assignment_weights_total = (
                weights
                if assignment_weights_total is None
                else assignment_weights_total + weights
            )

    stacked_metrics = jax.tree.map(
        lambda *values: jnp.mean(jnp.stack(values), axis=0),
        *metric_history,
    )
    return (
        _first_replica(replicated_state),
        key,
        stacked_metrics,
        assignment_counts_total,
        assignment_weights_total,
    )


@dataclass(frozen=True)
class CPDDAggerConfig(AlgorithmConfig):
    policy_config: SeqTransformerPolicyConfig = SeqTransformerPolicyConfig(
        network_config=SwitchTransformerBlockConfig(
            dim=256,
            num_experts=8,
            use_aux_loss=True,
            causal=True,
            mult=4,
            layer_norm_exp=False,
        ),
        block_depth=4,
        use_tanh=False,
    )
    hidden_size: int = 256
    sequence_length: int = 1
    learning_rate: float = 1e-5
    max_grad_norm: float | None = 1.0
    loss_type: DistillationLoss = "mse"
    num_epochs: int = 3
    min_std: float = 1e-4
    aux_loss_coefficient: float = 1e-3
    expansion_aux_loss_coefficient: float = 1e-2
    # A small penalty limits expansion-time policy drift while still routing
    # enough tokens to new experts for them to receive imitation gradients.
    new_expert_router_bias_penalty: float = 0.5
    use_task_one_hot: bool = False
    task_one_hot_dim: int = 45
    reference_regularization: bool = False
    reference_kl_coefficient: float = 0.0
    parameter_l2_coefficient: float = 0.0
    data_parallel_devices: int = 1


class CPDDAgger(OnPolicyAlgorithm[CPDDAggerConfig]):
    """DAgger student backed by the same context-1 MoE used by CPD."""

    policy: TrainState
    key: PRNGKeyArray
    config: CPDDAggerConfig = struct.field(pytree_node=False)
    env_config: EnvConfig = struct.field(pytree_node=False)
    gamma: float = struct.field(pytree_node=False)
    num_tasks: int = struct.field(pytree_node=False)
    num_experts: int = struct.field(pytree_node=False)
    old_num_experts: int = struct.field(pytree_node=False)
    parameter_mask: FrozenDict | dict | None = None
    eval_task_ids: Array | None = None
    stats: dict = field(
        default_factory=lambda: {
            "step": 0,
            "gradient_steps": 0,
            "environment_steps": 0,
        }
    )

    @staticmethod
    def _make_optimizer(config: CPDDAggerConfig):
        transformations = []
        if config.max_grad_norm is not None:
            transformations.append(
                optax.clip_by_global_norm(config.max_grad_norm)
            )
        transformations.append(optax.adam(config.learning_rate))
        return optax.chain(*transformations)

    @staticmethod
    def _make_policy(
        config: CPDDAggerConfig,
        action_dim: int,
    ) -> SeqTransformerPolicy:
        return SeqTransformerPolicy(
            action_dim=action_dim,
            config=config.policy_config,
            hidden_dim=config.hidden_size,
            seq_len=config.sequence_length,
        )

    @staticmethod
    @override
    def initialize(
        config: CPDDAggerConfig,
        env_config: EnvConfig,
        seed: int = 1,
    ) -> "CPDDAgger":
        if not isinstance(env_config.observation_space, gym.spaces.Box):
            raise TypeError("CPDDAgger requires continuous observations")
        if not isinstance(env_config.action_space, gym.spaces.Box):
            raise TypeError("CPDDAgger requires continuous actions")
        if config.sequence_length != 1:
            raise ValueError("CPDDAgger currently implements context=1 only")
        if config.loss_type not in ("mse", "kl", "reverse_kl"):
            raise ValueError(f"Unsupported loss: {config.loss_type}")
        if config.use_task_one_hot and config.task_one_hot_dim <= 0:
            raise ValueError("task_one_hot_dim must be positive")
        if not config.policy_config.network_config.use_aux_loss:
            raise ValueError("MoE expert tracking requires use_aux_loss=True")

        input_dim = int(env_config.observation_space.shape[-1])
        if config.use_task_one_hot:
            input_dim += config.task_one_hot_dim
        key, init_key = jax.random.split(jax.random.PRNGKey(seed))
        policy_net = CPDDAgger._make_policy(
            config,
            int(np.prod(env_config.action_space.shape)),
        )
        dummy_observations = jnp.zeros(
            (1, config.sequence_length, input_dim),
            dtype=jnp.float32,
        )
        policy = TrainState.create(
            apply_fn=policy_net.apply,
            params=policy_net.init(init_key, dummy_observations),
            tx=CPDDAgger._make_optimizer(config),
        )
        num_experts = config.policy_config.network_config.num_experts
        return CPDDAgger(
            policy=policy,
            key=key,
            config=config,
            env_config=env_config,
            gamma=config.gamma,
            num_tasks=config.num_tasks,
            num_experts=num_experts,
            old_num_experts=0,
            parameter_mask=None,
            eval_task_ids=None,
        )

    def _condition_observations(
        self,
        observations: Array,
        task_ids: Array | None,
    ) -> Array:
        observations = jnp.asarray(observations, dtype=jnp.float32)
        if not self.config.use_task_one_hot:
            return observations
        if task_ids is None:
            raise ValueError("task ids are required when one-hot conditioning is enabled")
        one_hot = jax.nn.one_hot(
            jnp.asarray(task_ids),
            self.config.task_one_hot_dim,
            dtype=jnp.float32,
        )
        return jnp.concatenate([observations, one_hot], axis=-1)

    def set_eval_task_ids(self, task_ids: Array | None) -> "CPDDAgger":
        if task_ids is not None:
            task_ids = jnp.asarray(task_ids, dtype=jnp.int32)
        return self.replace(eval_task_ids=task_ids)

    def _policy_labels_for_params(
        self,
        params: FrozenDict | dict,
        observations: Array,
        batch_size: int,
    ) -> tuple[Array, Array]:
        """Return a frozen policy's Gaussian labels on already-conditioned states."""
        means = []
        stds = []
        total = int(observations.shape[0])
        batch_size = max(1, int(batch_size))
        for start in range(0, total, batch_size):
            obs_batch = observations[start : start + batch_size]
            distribution, _ = self.policy.apply_fn(
                params,
                obs_batch[:, None, :],
                deterministic=True,
            )
            mean, std = jax.device_get(
                (distribution.mode(), distribution.stddev())
            )
            means.append(np.asarray(mean, dtype=np.float32))
            stds.append(np.asarray(std, dtype=np.float32))
        return jnp.asarray(np.concatenate(means, axis=0)), jnp.asarray(
            np.concatenate(stds, axis=0)
        )

    def sample_action_for_tasks(
        self,
        observations: Observation,
        task_ids: Array | None,
    ) -> tuple["CPDDAgger", Action]:
        conditioned = self._condition_observations(observations, task_ids)
        actions, key = _sample_policy_action(
            self.policy,
            conditioned,
            self.key,
        )
        return self.replace(key=key), np.asarray(jax.device_get(actions))

    def eval_action_for_tasks(
        self,
        observations: Observation,
        task_ids: Array | None,
    ) -> Action:
        conditioned = self._condition_observations(observations, task_ids)
        return np.asarray(
            jax.device_get(_eval_policy_action(self.policy, conditioned))
        )

    @override
    def sample_action(self, observation: Observation) -> tuple[Self, Action]:
        return self.sample_action_for_tasks(observation, self.eval_task_ids)

    @override
    def sample_action_and_aux(
        self,
        observation: Observation,
    ) -> tuple[Self, Action, AuxPolicyOutputs]:
        conditioned = self._condition_observations(
            observation,
            self.eval_task_ids,
        )
        action, log_prob, mean, std, key = _sample_policy_action_and_aux(
            self.policy,
            conditioned,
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
        conditioned = self._condition_observations(
            observations,
            self.eval_task_ids,
        )
        return np.asarray(
            jax.device_get(_eval_policy_action(self.policy, conditioned))
        )

    def _all_trainable_mask(self) -> FrozenDict:
        return jax.tree.map(
            lambda parameter: jnp.ones_like(parameter, dtype=jnp.float32),
            self.policy.params,
        )

    @staticmethod
    def _is_expert_parameter(
        path: tuple[str, ...],
        value: Array,
        num_experts: int,
    ) -> bool:
        return (
            "moe" in path
            and "experts" in path
            and value.ndim >= 1
            and value.shape[0] == num_experts
        )

    @staticmethod
    def _is_router_parameter(
        path: tuple[str, ...],
        value: Array,
        num_experts: int,
    ) -> bool:
        return (
            "moe" in path
            and "gate" in path
            and value.ndim >= 1
            and value.shape[-1] == num_experts
        )

    def set_trainable_parameters(self, mode: MaskMode) -> "CPDDAgger":
        if mode == "all":
            return self.replace(parameter_mask=None)

        flat_parameters = flatten_dict(unfreeze(self.policy.params))
        flat_mask = {}
        for path, parameter in flat_parameters.items():
            mask = jnp.ones_like(parameter, dtype=jnp.float32)
            is_expert = self._is_expert_parameter(
                path,
                parameter,
                self.num_experts,
            )
            is_router = self._is_router_parameter(
                path,
                parameter,
                self.num_experts,
            )
            if mode == "new_experts":
                mask = jnp.zeros_like(parameter, dtype=jnp.float32)
                if is_expert:
                    mask = mask.at[self.old_num_experts:].set(1.0)
                elif is_router:
                    mask = mask.at[..., self.old_num_experts:].set(1.0)
            elif mode == "freeze_old_experts" and is_expert:
                mask = mask.at[:self.old_num_experts].set(0.0)
            elif mode == "freeze_router" and is_router:
                mask = jnp.zeros_like(parameter, dtype=jnp.float32)
            flat_mask[path] = mask
        mask_tree = unflatten_dict(flat_mask)
        if isinstance(self.policy.params, FrozenDict):
            mask_tree = freeze(mask_tree)
        return self.replace(parameter_mask=mask_tree)

    def expand_experts(self, num_experts_to_add: int) -> "CPDDAgger":
        if num_experts_to_add <= 0:
            return self

        old_count = self.num_experts
        new_count = old_count + num_experts_to_add
        new_network_config = dataclasses.replace(
            self.config.policy_config.network_config,
            num_experts=new_count,
        )
        new_policy_config = dataclasses.replace(
            self.config.policy_config,
            network_config=new_network_config,
        )
        new_config = dataclasses.replace(
            self.config,
            policy_config=new_policy_config,
        )
        new_policy_net = self._make_policy(
            new_config,
            int(np.prod(self.env_config.action_space.shape)),
        )

        input_dim = int(self.env_config.observation_space.shape[-1])
        if new_config.use_task_one_hot:
            input_dim += new_config.task_one_hot_dim
        key, init_key, source_key = jax.random.split(self.key, 3)
        initialized = new_policy_net.init(
            init_key,
            jnp.zeros(
                (1, new_config.sequence_length, input_dim),
                dtype=jnp.float32,
            ),
        )
        old_flat = flatten_dict(unfreeze(self.policy.params))
        new_flat = flatten_dict(unfreeze(initialized))
        source_indices = jax.random.randint(
            source_key,
            (num_experts_to_add,),
            minval=0,
            maxval=old_count,
        )

        merged = {}
        noise_key = key
        for path, initialized_value in new_flat.items():
            old_value = old_flat.get(path)
            if old_value is None:
                merged[path] = initialized_value
                continue
            if old_value.shape == initialized_value.shape:
                merged[path] = old_value
                continue

            is_expert = (
                "moe" in path
                and "experts" in path
                and old_value.shape[0] == old_count
                and initialized_value.shape[0] == new_count
            )
            is_router = (
                "moe" in path
                and "gate" in path
                and old_value.shape[-1] == old_count
                and initialized_value.shape[-1] == new_count
            )
            if is_expert:
                noise_key, leaf_key = jax.random.split(noise_key)
                copied = old_value[source_indices]
                copied += 1e-4 * jax.random.normal(leaf_key, copied.shape)
                merged[path] = initialized_value.at[:old_count].set(
                    old_value
                ).at[old_count:].set(copied)
            elif is_router:
                noise_key, leaf_key = jax.random.split(noise_key)
                copied = old_value[..., source_indices]
                copied += 1e-4 * jax.random.normal(leaf_key, copied.shape)
                if path[-1] == "bias":
                    copied -= new_config.new_expert_router_bias_penalty
                merged[path] = initialized_value.at[..., :old_count].set(
                    old_value
                ).at[..., old_count:].set(copied)
            else:
                raise ValueError(
                    f"Unexpected parameter shape change at {path}: "
                    f"{old_value.shape} -> {initialized_value.shape}"
                )

        parameters = freeze(unflatten_dict(merged))
        policy = TrainState.create(
            apply_fn=new_policy_net.apply,
            params=parameters,
            tx=self._make_optimizer(new_config),
        )
        expanded = self.replace(
            policy=policy,
            key=noise_key,
            config=new_config,
            num_experts=new_count,
            old_num_experts=old_count,
            parameter_mask=None,
        )
        return expanded.set_trainable_parameters("new_experts")

    def replace_policy_params(
        self,
        parameters: FrozenDict,
        reset_optimizer: bool = True,
    ) -> "CPDDAgger":
        if not reset_optimizer:
            return self.replace(
                policy=self.policy.replace(params=parameters)
            )
        policy = TrainState.create(
            apply_fn=self.policy.apply_fn,
            params=parameters,
            tx=self._make_optimizer(self.config),
        )
        return self.replace(policy=policy)

    def distill_update(
        self,
        dataset: dict[str, Array],
        batch_size: int,
        aux_loss_coefficient: float | None = None,
        reference_params: FrozenDict | dict | None = None,
    ) -> tuple["CPDDAgger", LogDict]:
        prepare_start = time.time()
        observations = jnp.asarray(
            dataset["observations"],
            dtype=jnp.float32,
        )
        task_ids = dataset.get("task_ids")
        observations = self._condition_observations(observations, task_ids)
        teacher_means = jnp.asarray(
            dataset["teacher_means"],
            dtype=jnp.float32,
        )
        teacher_stds = jnp.asarray(
            dataset["teacher_stds"],
            dtype=jnp.float32,
        )
        if reference_params is None:
            reference_params = self.policy.params
            reference_means = jnp.zeros_like(teacher_means)
            reference_stds = jnp.ones_like(teacher_stds)
            reference_kl_coefficient = 0.0
            parameter_l2_coefficient = 0.0
        else:
            reference_means, reference_stds = self._policy_labels_for_params(
                reference_params,
                observations,
                batch_size,
            )
            reference_kl_coefficient = float(
                self.config.reference_kl_coefficient
            )
            parameter_l2_coefficient = float(
                self.config.parameter_l2_coefficient
            )
        if observations.ndim != 2 or len(observations) == 0:
            raise ValueError(
                f"Expected non-empty [N,D] observations, got {observations.shape}"
            )

        mask = self.parameter_mask
        if mask is None:
            mask = self._all_trainable_mask()
        if aux_loss_coefficient is None:
            aux_loss_coefficient = self.config.aux_loss_coefficient
        prepare_seconds = time.time() - prepare_start
        data_parallel_devices = max(
            1,
            min(
                int(self.config.data_parallel_devices),
                jax.local_device_count(),
            ),
        )
        use_data_parallel = (
            data_parallel_devices > 1
            and batch_size % data_parallel_devices == 0
        )
        distill_start = time.time()
        state, key, metrics, counts, weights = _distill_epochs_data_parallel(
            self.policy,
            self.key,
            observations,
            teacher_means,
            teacher_stds,
            reference_means,
            reference_stds,
            reference_params,
            mask,
            batch_size=batch_size,
            num_epochs=self.config.num_epochs,
            loss_type=self.config.loss_type,
            min_std=self.config.min_std,
            aux_loss_coefficient=aux_loss_coefficient,
            reference_kl_coefficient=reference_kl_coefficient,
            parameter_l2_coefficient=parameter_l2_coefficient,
            num_experts=self.num_experts,
            num_devices=data_parallel_devices,
        )
        logs = jax.tree.map(float, metrics)
        counts, weights = jax.device_get((counts, weights))
        distill_compute_seconds = time.time() - distill_start
        logs["optimization/data_parallel_devices"] = data_parallel_devices
        logs["optimization/data_parallel_enabled"] = float(use_data_parallel)
        logs["time/data_prepare_seconds"] = prepare_seconds
        logs["time/distill_compute_seconds"] = distill_compute_seconds
        for layer_index in range(counts.shape[0]):
            dead_experts = 0
            for expert_index in range(self.num_experts):
                count = int(counts[layer_index, expert_index])
                if count == 0:
                    dead_experts += 1
                prefix = (
                    f"experts/layer_{layer_index}/expert_{expert_index}"
                )
                logs[f"{prefix}/assignments"] = count
                logs[f"{prefix}/weight"] = float(
                    weights[layer_index, expert_index]
                )
            logs[f"experts/layer_{layer_index}/dead_count"] = dead_experts

        num_batches = max(1, int(np.ceil(len(observations) / batch_size)))
        updates = self.config.num_epochs * num_batches
        stats = dict(self.stats)
        stats["step"] = stats.get("step", 0) + updates
        stats["gradient_steps"] = (
            stats.get("gradient_steps", 0) + updates
        )
        return self.replace(
            policy=state,
            key=key,
            stats=stats,
        ), logs

    @override
    def update(
        self,
        data,
        dones=None,
        next_obs=None,
    ) -> tuple[Self, LogDict]:
        del dones, next_obs
        if not isinstance(data, dict):
            raise TypeError("CPDDAgger.update expects a labeled dataset")
        return self.distill_update(
            data,
            batch_size=len(data["observations"]),
        )

    @override
    def get_num_params(self) -> dict[str, int]:
        return {
            "policy": sum(
                leaf.size
                for leaf in jax.tree_util.tree_leaves(self.policy.params)
            )
        }

    def _collect_dagger_rollout(
        self,
        envs,
        context: DAggerStageContext,
        observations: dict[str, np.ndarray],
        steps_per_task: int,
        teacher_beta: float,
        rng: np.random.Generator,
        student_behavior: bool = False,
    ) -> tuple[
        "CPDDAgger",
        dict[str, np.ndarray],
        dict[str, dict[str, np.ndarray]],
        dict[str, np.ndarray],
    ]:
        task_names = context.task_names
        num_envs_per_task = envs.num_envs_per_task
        collected = {task_name: 0 for task_name in task_names}
        data = {
            task_name: {
                "observations": [],
                "teacher_means": [],
                "teacher_stds": [],
                "task_ids": [],
            }
            for task_name in task_names
        }
        episodic_success = {
            task_name: np.zeros(num_envs_per_task, dtype=bool)
            for task_name in task_names
        }
        completed_successes = {
            task_name: []
            for task_name in task_names
        }

        student = self
        while any(collected[task] < steps_per_task for task in task_names):
            slices = {}
            raw_batches = []
            id_batches = []
            start = 0
            for task_name in task_names:
                batch = observations[task_name]
                end = start + len(batch)
                slices[task_name] = slice(start, end)
                raw_batches.append(batch)
                id_batches.append(np.full(
                    len(batch),
                    context.seen_tasks.index(task_name),
                    dtype=np.int32,
                ))
                start = end
            raw_observations = np.concatenate(raw_batches, axis=0)
            task_ids = np.concatenate(id_batches, axis=0)
            if student_behavior:
                student, student_actions = student.sample_action_for_tasks(
                    raw_observations,
                    task_ids,
                )
            else:
                student_actions = student.eval_action_for_tasks(
                    raw_observations,
                    task_ids,
                )

            behavior_actions = {}
            teacher_outputs = {}
            for task_name in task_names:
                task_slice = slices[task_name]
                teacher = context.teachers[task_name]
                if student_behavior:
                    teacher_mean, teacher_std = _teacher_label(
                        teacher.policy,
                        jnp.asarray(observations[task_name], dtype=jnp.float32),
                    )
                    teacher_mean, teacher_std = jax.device_get(
                        (teacher_mean, teacher_std)
                    )
                    behavior_actions[task_name] = student_actions[task_slice]
                else:
                    (
                        teacher_action,
                        teacher_mean,
                        teacher_std,
                        teacher_key,
                    ) = _teacher_label_and_action(
                        teacher.policy,
                        jnp.asarray(observations[task_name], dtype=jnp.float32),
                        teacher.key,
                    )
                    teacher_action, teacher_mean, teacher_std = jax.device_get(
                        (teacher_action, teacher_mean, teacher_std)
                    )
                    context.teachers[task_name] = teacher.replace(key=teacher_key)
                    use_teacher = rng.random(num_envs_per_task) < teacher_beta
                    behavior_actions[task_name] = np.where(
                        use_teacher[:, None],
                        np.asarray(teacher_action),
                        student_actions[task_slice],
                    )
                teacher_outputs[task_name] = (
                    np.asarray(teacher_mean),
                    np.asarray(teacher_std),
                )

            next_observations, _, dones, infos = envs.step(behavior_actions)
            for task_name in task_names:
                success = np.asarray(
                    infos[task_name].get(
                        "success",
                        np.zeros(num_envs_per_task),
                    ),
                    dtype=bool,
                )
                episodic_success[task_name] |= success
                for env_index in np.flatnonzero(dones[task_name]):
                    completed_successes[task_name].append(
                        float(episodic_success[task_name][env_index])
                    )
                    episodic_success[task_name][env_index] = False

                remaining = steps_per_task - collected[task_name]
                take = min(num_envs_per_task, remaining)
                if take <= 0:
                    continue
                teacher_mean, teacher_std = teacher_outputs[task_name]
                task_id = context.seen_tasks.index(task_name)
                data[task_name]["observations"].append(
                    observations[task_name][:take]
                )
                data[task_name]["teacher_means"].append(
                    teacher_mean[:take]
                )
                data[task_name]["teacher_stds"].append(
                    teacher_std[:take]
                )
                data[task_name]["task_ids"].append(
                    np.full(take, task_id, dtype=np.int32)
                )
                collected[task_name] += take
            observations = next_observations

        finalized = {
            task_name: {
                key: np.concatenate(values, axis=0)
                for key, values in task_data.items()
            }
            for task_name, task_data in data.items()
        }
        success_arrays = {
            task_name: np.asarray(values, dtype=np.float32)
            for task_name, values in completed_successes.items()
        }
        return student, observations, finalized, success_arrays

    @staticmethod
    def _merge_task_datasets(
        datasets: dict[str, dict[str, np.ndarray]],
    ) -> dict[str, np.ndarray]:
        return {
            key: np.concatenate(
                [dataset[key] for dataset in datasets.values()],
                axis=0,
            )
            for key in (
                "observations",
                "teacher_means",
                "teacher_stds",
                "task_ids",
            )
        }

    @staticmethod
    def _merge_replay(
        current: dict[str, np.ndarray],
        replay: dict[str, np.ndarray] | None,
    ) -> dict[str, np.ndarray]:
        if replay is None:
            return current
        return {
            key: np.concatenate([current[key], replay[key]], axis=0)
            for key in current
        }

    @staticmethod
    def _concatenate_optional_replay(
        first: dict[str, np.ndarray] | None,
        second: dict[str, np.ndarray] | None,
    ) -> dict[str, np.ndarray] | None:
        if first is None:
            return second
        if second is None:
            return first
        return {
            key: np.concatenate([first[key], second[key]], axis=0)
            for key in first
        }

    @override
    def train(
        self,
        config: CPDDAggerTrainingConfig,
        envs: GymVectorEnv,
        env_config: EnvConfig,
        run_timestamp: str | None = None,
        seed: int = 1,
        track: bool = True,
        checkpoint_manager: ocp.CheckpointManager | None = None,
        checkpoint_metadata: CheckpointMetadata | None = None,
        buffer_checkpoint: ReplayBufferCheckpoint | None = None,
        stage_context: DAggerStageContext | None = None,
    ) -> Self:
        del (
            run_timestamp,
            checkpoint_manager,
            checkpoint_metadata,
            buffer_checkpoint,
        )
        if stage_context is None:
            raise ValueError("CPDDAgger.train requires a DAggerStageContext")
        if not 0.0 <= config.replay_fraction < 1.0:
            raise ValueError("replay_fraction must be in [0, 1)")
        if not 0.0 <= config.current_stage_replay_fraction <= 1.0:
            raise ValueError(
                "current_stage_replay_fraction must be in [0, 1]"
            )
        if config.rollout_steps <= 0 or config.total_steps <= 0:
            raise ValueError("rollout_steps and total_steps must be positive")

        context = stage_context
        task_count = len(context.task_names)
        transitions_per_iteration = config.rollout_steps * task_count
        num_iterations = int(np.ceil(
            config.total_steps / transitions_per_iteration
        ))
        observations = envs.reset()
        rng = np.random.default_rng(
            seed + 10_000 * context.stage_index
        )
        stage_steps = 0
        best_score = -np.inf
        start_time = time.time()
        last_log_stage_step = 0
        student = self
        reference_params = (
            self.policy.params
            if self.config.reference_regularization
            and (
                self.config.reference_kl_coefficient > 0.0
                or self.config.parameter_l2_coefficient > 0.0
            )
            else None
        )
        next_checkpoint_step = (
            int(config.checkpoint_interval_steps)
            if int(config.checkpoint_interval_steps) > 0
            else None
        )

        for iteration in range(num_iterations):
            iteration_start = time.time()
            remaining = config.total_steps - stage_steps
            steps_per_task = min(
                config.rollout_steps,
                int(np.ceil(remaining / task_count)),
            )
            progress = iteration / max(1, num_iterations - 1)
            teacher_beta = (
                config.teacher_beta_start
                + progress
                * (config.teacher_beta_end - config.teacher_beta_start)
            )
            rollout_start = time.time()
            (
                student,
                observations,
                per_task_dataset,
                rollout_successes,
            ) = student._collect_dagger_rollout(
                envs,
                context,
                observations,
                steps_per_task,
                teacher_beta,
                rng,
                config.student_behavior,
            )
            rollout_seconds = time.time() - rollout_start
            merge_start = time.time()
            current_dataset = self._merge_task_datasets(per_task_dataset)
            collected_steps = min(
                len(current_dataset["observations"]),
                remaining,
            )
            if collected_steps < len(current_dataset["observations"]):
                current_dataset = {
                    key: value[:collected_steps]
                    for key, value in current_dataset.items()
                }
            stage_steps += collected_steps

            replay_samples = int(
                collected_steps
                * config.replay_fraction
                / max(1e-8, 1.0 - config.replay_fraction)
            )
            previous_tasks = [
                task
                for task in context.seen_tasks
                if task not in context.task_names
            ]
            previous_replay_count = 0
            current_replay_count = 0
            if previous_tasks:
                current_replay_samples = int(
                    replay_samples
                    * config.current_stage_replay_fraction
                )
                previous_replay_samples = (
                    replay_samples - current_replay_samples
                )
                previous_replay = context.replay_buffer.sample(
                    previous_replay_samples,
                    previous_tasks,
                )
                current_replay = context.replay_buffer.sample(
                    current_replay_samples,
                    context.task_names,
                )
                # The first update of a new stage has no current-task replay
                # yet. Give that unused quota to previous tasks instead of
                # silently shrinking the training batch.
                if (
                    current_replay is None
                    and current_replay_samples > 0
                ):
                    extra_previous_replay = context.replay_buffer.sample(
                        current_replay_samples,
                        previous_tasks,
                    )
                    previous_replay = self._concatenate_optional_replay(
                        previous_replay,
                        extra_previous_replay,
                    )
                if previous_replay is not None:
                    previous_replay_count = len(
                        previous_replay["observations"]
                    )
                if current_replay is not None:
                    current_replay_count = len(
                        current_replay["observations"]
                    )
                replay_dataset = self._concatenate_optional_replay(
                    previous_replay,
                    current_replay,
                )
            else:
                replay_dataset = context.replay_buffer.sample(
                    replay_samples,
                    context.task_names,
                )
                if replay_dataset is not None:
                    current_replay_count = len(
                        replay_dataset["observations"]
                    )
            replay_samples = (
                0
                if replay_dataset is None
                else len(replay_dataset["observations"])
            )
            training_dataset = self._merge_replay(
                current_dataset,
                replay_dataset,
            )
            merge_seconds = time.time() - merge_start
            warmup_active = (
                context.stage_index > 0
                and iteration < config.expansion_warmup_iterations
            )
            update_start = time.time()
            student, update_logs = student.distill_update(
                training_dataset,
                batch_size=config.batch_size,
                reference_params=reference_params,
                aux_loss_coefficient=(
                    student.config.expansion_aux_loss_coefficient
                    if warmup_active
                    else student.config.aux_loss_coefficient
                ),
            )
            update_seconds = time.time() - update_start
            if config.replay_fraction > 0.0:
                for task_name, dataset in per_task_dataset.items():
                    context.replay_buffer.add(task_name, dataset)

            if (
                context.stage_index > 0
                and iteration + 1 == config.expansion_warmup_iterations
            ):
                student = student.set_trainable_parameters(
                    "freeze_old_experts"
                )

            total_steps = context.step_offset + stage_steps
            stats = dict(student.stats)
            stats["environment_steps"] = total_steps
            student = student.replace(stats=stats)
            elapsed = max(time.time() - start_time, 1e-6)
            iteration_seconds = max(time.time() - iteration_start, 1e-6)
            logs: dict[str, float | int] = {
                **update_logs,
                "charts/SPS": int(stage_steps / elapsed),
                "charts/rollout_SPS": int(
                    collected_steps / max(rollout_seconds, 1e-6)
                ),
                "charts/stage": context.stage_index + 1,
                "charts/stage_step": stage_steps,
                "charts/total_steps": total_steps,
                "charts/teacher_beta": teacher_beta,
                "data/current_samples": collected_steps,
                "data/replay_samples": replay_samples,
                "data/previous_replay_samples": previous_replay_count,
                "data/current_replay_samples": current_replay_count,
                "data/replay_size": context.replay_buffer.total_size(),
                "data/num_experts": student.num_experts,
                "time/rollout_seconds": rollout_seconds,
                "time/dataset_merge_seconds": merge_seconds,
                "time/update_seconds": update_seconds,
                "time/iteration_seconds": iteration_seconds,
                "optimization/gradient_steps": student.stats[
                    "gradient_steps"
                ],
            }
            for task_name, successes in rollout_successes.items():
                if len(successes):
                    logs[
                        f"rollout/{task_name}_success"
                    ] = float(np.mean(successes))

            should_evaluate = (
                config.evaluation_interval > 0
                and (
                    (iteration + 1) % config.evaluation_interval == 0
                    or iteration + 1 == num_iterations
                )
            )
            if should_evaluate:
                student, current_score, current_per_task = (
                    context.evaluation_fn(student, context.task_names)
                )
                student, total_score, total_per_task = (
                    context.evaluation_fn(student, context.seen_tasks)
                )
                current_baseline = float(np.mean([
                    context.teacher_baselines[task]
                    for task in context.task_names
                ]))
                current_ratio = (
                    current_score / current_baseline
                    if current_baseline > 0.0
                    else 0.0
                )
                logs.update({
                    "evaluation/current_avg_score": current_score,
                    "evaluation/current_avg_ratio": current_ratio,
                    "evaluation/total_score": total_score,
                })
                logs.update({
                    f"evaluation/current/{task}": score
                    for task, score in current_per_task.items()
                })
                logs.update({
                    f"evaluation/seen/{task}": score
                    for task, score in total_per_task.items()
                })
                print(
                    f"Stage {context.stage_index + 1}/{context.total_stages} "
                    f"iteration {iteration + 1}/{num_iterations}: "
                    f"stage_steps={stage_steps}, beta={teacher_beta:.3f}, "
                    f"current={current_score:.3f}, "
                    f"ratio={current_ratio:.3f}, total={total_score:.3f}"
                )
                if total_score > best_score:
                    best_score = total_score
                    if context.checkpoint_fn is not None:
                        context.checkpoint_fn(student, total_score)

            should_checkpoint = (
                context.checkpoint_fn is not None
                and next_checkpoint_step is not None
                and (
                    stage_steps >= next_checkpoint_step
                    or iteration + 1 == num_iterations
                )
            )
            if should_checkpoint:
                context.checkpoint_fn(student, float(total_steps))
                while (
                    next_checkpoint_step is not None
                    and stage_steps >= next_checkpoint_step
                ):
                    next_checkpoint_step += int(config.checkpoint_interval_steps)

            logs["time/iteration_seconds"] = max(
                time.time() - iteration_start,
                1e-6,
            )
            should_print_log = (
                (
                    config.log_interval_steps > 0
                    and stage_steps - last_log_stage_step
                    >= config.log_interval_steps
                )
                or iteration + 1 == num_iterations
            )
            if should_print_log:
                last_log_stage_step = stage_steps
                print(
                    f"Stage {context.stage_index + 1}/{context.total_stages} "
                    f"iteration {iteration + 1}/{num_iterations}: "
                    f"stage_steps={stage_steps}/{config.total_steps}, "
                    f"total_steps={total_steps}, "
                    f"samples={collected_steps}, "
                    f"rollout={rollout_seconds:.2f}s, "
                    f"merge={merge_seconds:.2f}s, "
                    f"update={update_seconds:.2f}s, "
                    f"prepare={float(update_logs.get('time/data_prepare_seconds', 0.0)):.2f}s, "
                    f"compute={float(update_logs.get('time/distill_compute_seconds', 0.0)):.2f}s, "
                    f"SPS={logs['charts/SPS']}, "
                    f"rollout_SPS={logs['charts/rollout_SPS']}, "
                    f"grad_steps={student.stats['gradient_steps']}, "
                    f"loss={float(update_logs.get('losses/total', 0.0)):.6f}"
                )

            if track:
                log(logs, step=total_steps)

        return student
