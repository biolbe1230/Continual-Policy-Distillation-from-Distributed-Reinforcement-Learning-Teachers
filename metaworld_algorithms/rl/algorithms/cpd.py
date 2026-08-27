"""
Distillation Transformer with Kickstarting Workers(CPD) Algorithm
"""
from collections import defaultdict
from dataclasses import dataclass,field
from typing import Literal
from typing_extensions import Self
from typing_extensions import override, List
import importlib.util
import jax
import jax.numpy as jnp
import jax.flatten_util
import distrax
import optax
import gymnasium as gym
import copy
import dataclasses
import pathlib
from flax.core.frozen_dict import freeze, unfreeze
from flax.traverse_util import flatten_dict, unflatten_dict
from jaxtyping import Array, Float
from functools import partial
import re
import time
import numpy as np
import matplotlib.pyplot as plt
from flax import struct
from flax.core import FrozenDict
from collections.abc import Callable

def _load_trac_start_fn():
    try:
        from trac_optimizer.experimental.jax.trac import start_trac

        return start_trac, None
    except ImportError as error:
        import_error = error

    package_spec = importlib.util.find_spec("trac_optimizer")
    if package_spec is None or package_spec.submodule_search_locations is None:
        return None, import_error

    for package_dir in package_spec.submodule_search_locations:
        trac_path = pathlib.Path(package_dir) / "experimental" / "jax" / "trac.py"
        if not trac_path.exists():
            continue
        module_spec = importlib.util.spec_from_file_location(
            "_trac_optimizer_experimental_jax_trac",
            trac_path,
        )
        if module_spec is None or module_spec.loader is None:
            continue
        module = importlib.util.module_from_spec(module_spec)
        try:
            module_spec.loader.exec_module(module)
        except ImportError as error:
            return None, error
        return getattr(module, "start_trac", None), None

    return None, import_error


_start_trac = None
_start_trac_import_error = None

from flax.training.train_state import TrainState
from jaxtyping import Array, Float, PRNGKeyArray, PyTree
import wandb
from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.config.networks import (
    SeqTransformerPolicyConfig,
    SeqMLPPolicyConfig,
    BRMoEPolicyConfig,
    ContinuousActionPolicyConfig,
)
from metaworld_algorithms.config.rl import AlgorithmConfig, OffPolicyTrainingConfig
from metaworld_algorithms.rl.networks import (
    SeqTransformerPolicy,
    SeqMLPPolicy,
    BRMoEPolicy,
    ContinuousActionPolicy,
)

CPD_SEQ_LEN = 1
from metaworld_algorithms.types import (
    Action,
    AuxPolicyOutputs,
    GymVectorEnv,
    LogDict,
    LogProb,
    Observation,
    Value,
)
from .base import OffPolicyAlgorithm


@jax.jit
def _sample_action(
    policy: TrainState, obs: Observation, key: PRNGKeyArray
) -> tuple[Float[Array, "... action_dim"], PRNGKeyArray]:
    dist: distrax.Distribution
    dist, _ = policy.apply_fn(policy.params, obs)
    key, action_key = jax.random.split(key)
    action = dist.sample(seed=action_key)
    return action, key

@jax.jit
def _eval_action(
    policy: TrainState, observation: Observation
) -> Float[Array, "... action_dim"]:
    dist: distrax.Distribution
    dist, _ = policy.apply_fn(policy.params, observation)
    action = dist.mode()
    return jnp.clip(action, -1.0, 1.0)
    # return action

@jax.jit
def _sample_action_dist(
    policy: TrainState,
    observation: Observation,
    key: PRNGKeyArray,
) -> tuple[
    Action,
    LogProb,
    Action,
    Action,
    PRNGKeyArray,
]:
    dist: distrax.Distribution
    key, action_key = jax.random.split(key)
    dist, _ = policy.apply_fn(policy.params, observation)
    action, action_log_prob = dist.sample_and_log_prob(seed=action_key)
    return action, action_log_prob, dist.mode(), dist.stddev(), key  # pyright: ignore[reportReturnType]

@jax.jit
def _sample_action_dist_and_value(
    policy: TrainState,
    value_function: TrainState,
    observation: Observation,
    key: PRNGKeyArray,
) -> tuple[
    Action,
    LogProb,
    Action,
    Action,
    Value,
    PRNGKeyArray,
]:
    dist: distrax.Distribution
    key, action_key = jax.random.split(key)
    dist, _ = policy.apply_fn(policy.params, observation)
    action, action_log_prob = dist.sample_and_log_prob(seed=action_key)
    value = value_function.apply_fn(value_function.params, observation)
    return action, action_log_prob, dist.mode(), dist.stddev(), value, key  # pyright: ignore[reportReturnType]

def _safe_square_grad(grads, params):
    # grads 可能包含 None（理论上 jax.grad 通常返回 arrays，但保险起见）
    def _sq(g, p):
        return jnp.square(jnp.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)) if g is not None else jnp.zeros_like(p)
    return jax.tree_map(_sq, grads, params)

# 递归实现 apply（简洁实现，递归遍历两棵树）
def _apply_mask_recursive(grads_node, mask_node):
    if isinstance(grads_node, dict):
        out = {}
        for key in grads_node:
            gchild = grads_node[key]
            mchild = mask_node.get(key, None) if isinstance(mask_node, dict) else None
            out[key] = _apply_mask_recursive(gchild, mchild)
        return out
    else:
        # leaf array
        g = grads_node
        if mask_node is None:
            return g
        else:
            return jnp.asarray(g) * jnp.asarray(mask_node)

def apply_mask_to_grads(self, grads: FrozenDict, mask_tree: FrozenDict):
    grads_un = unfreeze(grads)
    mask_un = unfreeze(mask_tree)
    masked_un = _apply_mask_recursive(grads_un, mask_un)
    return freeze(masked_un)

def _match_mask_to_params(mask_tree: FrozenDict | dict | None, params: FrozenDict | dict):
    if mask_tree is None:
        return None

    mask_flat = flatten_dict(unfreeze(mask_tree) if isinstance(mask_tree, FrozenDict) else mask_tree)
    params_is_frozen = isinstance(params, FrozenDict)
    params_un = unfreeze(params) if params_is_frozen else params
    params_flat = flatten_dict(params_un)
    matched_flat = {
        key: jnp.asarray(mask_flat.get(key, jnp.ones_like(value)), dtype=jnp.float32)
        for key, value in params_flat.items()
    }
    matched = unflatten_dict(matched_flat)
    return freeze(matched) if params_is_frozen else matched


def _maybe_start_trac(
    optimizer: optax.GradientTransformation,
    use_trac: bool,
    context: str,
) -> optax.GradientTransformation:
    global _start_trac, _start_trac_import_error
    if not use_trac:
        return optimizer
    if _start_trac is None and _start_trac_import_error is None:
        _start_trac, _start_trac_import_error = _load_trac_start_fn()
    if _start_trac is None:
        raise ImportError(
            "CPDConfig.use_trac=True requires the TRAC optimizer package. "
            "Install it with `pip install trac-optimizer`."
        ) from _start_trac_import_error
    print(f"\033[34m[{context}] Using TRAC optimizer.\033[0m")
    return _start_trac(optimizer)

            
@dataclass(frozen=True)
class CPDConfig(AlgorithmConfig):
    """
    初始化参数
    """
    policy_config: SeqTransformerPolicyConfig | SeqMLPPolicyConfig | BRMoEPolicyConfig | ContinuousActionPolicyConfig = SeqTransformerPolicyConfig()
    normalize_advantages: bool = True
    num_tasks: int = 1
    target_kl: float | None = None
    learning_rate: float =  3e-4
    distill_loss: Literal["MSE", "pureMSE", "KL"] = "MSE" # MSE or KL
    continual_regularization: Literal["none", "ewc", "kl"] = "none"
    ewc_lambda: float = 0.0
    ewc_fisher_samples: int = 4096
    ewc_fisher_batch_size: int = 256
    ewc_fisher_floor: float = 1e-5
    kl_lambda: float = 0.0
    distill_num_epochs: int = 64
    hidden_size: int = 128
    test_envs: int = 0
    use_one_hot: bool = False
    use_te: bool = False
    use_task_one_hot: bool = False
    task_one_hot_dim: int = 0
    moe_vis: bool = False
    use_tanh: bool = False
    te_len: int = 16
    use_trac: bool = False
    use_task_id: bool = False
    task_router_loss_coef: float = 1.0
    orthogonal_grad_projection: bool = True
    orthogonal_grad_projection_scope: Literal["moe", "gate", "all"] = "all"
    orthogonal_grad_projection_eps: float = 1e-8
    router_replay_loss_coef: float = 0.0
    router_current_target_loss_coef: float = 0.0
    router_replay_experts_per_task: int = 2
    router_full_balance_loss_coef: float = 0.0
    router_task_specialization_loss_coef: float = 0.0
    router_task_specialization_num_tasks: int = 0
    aux_loss_coef: float = 0.1
    aux_loss_min_coef: float = 0.002
    aux_loss_decay_per_1000_steps: float = 0.05
    # TODO: other configs


class CPD(OffPolicyAlgorithm[CPDConfig]):
    """
    参数
    """
    policy: TrainState
    key: PRNGKeyArray
    CPD_config_copy: CPDConfig
    env_config_copy:  EnvConfig
    num_tasks: int = struct.field(pytree_node=False)
    gamma: float = struct.field(pytree_node=False)
    normalize_advantages: bool = struct.field(pytree_node=False)
    target_kl: float | None = struct.field(pytree_node=False)
    distill_loss: Literal["MSE", "KL"] = struct.field(pytree_node=False) # MSE or KL
    distill_epoch: int = struct.field(pytree_node=False)
    policy_kind: str = struct.field(pytree_node=False)
    task_embed: List[dict] = struct.field(pytree_node=False)
    test_envs: int = struct.field(pytree_node=False)
    use_one_hot: bool = struct.field(pytree_node=False)
    use_te : bool = struct.field(pytree_node=False)
    use_task_one_hot: bool = struct.field(pytree_node=False)
    use_tanh : bool = struct.field(pytree_node=False)
    use_task_id: bool = struct.field(pytree_node=False)
    task_router_loss_coef: float = struct.field(pytree_node=False)
    moe_vis: bool = struct.field(pytree_node=False)
    num_experts : int = struct.field(pytree_node=False)
    _param_mask: FrozenDict | None = struct.field(pytree_node=False)
    stats: dict = field(default_factory=lambda: {'count': 0, 'step': 0})
    # TODO: other fields

    """
    初始化
    """
    @override
    @staticmethod
    def initialize(config: CPDConfig, env_config: EnvConfig, seed: int = 42) -> "CPD":
        assert isinstance(env_config.action_space, gym.spaces.Box), (
            "Non-box spaces currently not supported."
        )
        assert isinstance(env_config.observation_space, gym.spaces.Box), (
            "Non-box spaces currently not supported."
        )

        master_key = jax.random.PRNGKey(seed)
        algorithm_key, policy_init_key = jax.random.split(master_key, 2)
        dummy_obs = jnp.array(
            [env_config.observation_space.sample() for _ in range(config.num_tasks)]
        )
        if isinstance(config.policy_config, ContinuousActionPolicyConfig):
            policy_net = ContinuousActionPolicy(
                action_dim=env_config.action_space.shape[0],
                config=config.policy_config,
            )
        elif isinstance(config.policy_config, SeqTransformerPolicyConfig):
            policy_net = SeqTransformerPolicy(
                action_dim=env_config.action_space.shape[0],
                config = config.policy_config,
                hidden_dim=config.hidden_size,
                seq_len=CPD_SEQ_LEN,
            )
            # if config.use_one_hot == False:
            #     dummy_obs = dummy_obs[:, :-config.test_envs]
            if config.use_te == True:
                print("use task embed")
                dummy_obs = jnp.concatenate([dummy_obs, jnp.zeros((config.num_tasks,config.te_len))], axis=-1)
            if config.use_task_one_hot:
                print(f"use {config.task_one_hot_dim}-dimensional task one-hot")
                dummy_obs = jnp.concatenate(
                    [dummy_obs, jnp.zeros((config.num_tasks, config.task_one_hot_dim))],
                    axis=-1,
                )
            print(f"[CPD] Init SeqTransformerPolicy with dummy_obs.shape={dummy_obs.shape}")
            # print(dummy_obs.shape)
        elif isinstance(config.policy_config, SeqMLPPolicyConfig):
            policy_net = SeqMLPPolicy(
                action_dim=env_config.action_space.shape[0],
                config=config.policy_config,
                hidden_dim=config.hidden_size,
                seq_len=CPD_SEQ_LEN,
            )
            if config.use_te == True:
                print("use task embed")
                dummy_obs = jnp.concatenate([dummy_obs, jnp.zeros((config.num_tasks,config.te_len))], axis=-1)
            if config.use_task_one_hot:
                print(f"use {config.task_one_hot_dim}-dimensional task one-hot")
                dummy_obs = jnp.concatenate(
                    [dummy_obs, jnp.zeros((config.num_tasks, config.task_one_hot_dim))],
                    axis=-1,
                )
            print(f"[CPD] Init SeqMLPPolicy with dummy_obs.shape={dummy_obs.shape}")
        elif isinstance(config.policy_config, BRMoEPolicyConfig):
            policy_net = BRMoEPolicy(
                action_dim=env_config.action_space.shape[0],
                config=config.policy_config,
                hidden_dim=config.hidden_size,
                seq_len=CPD_SEQ_LEN,
            )
            print(f"[CPD] Init BRMoEPolicy with dummy_obs.shape={dummy_obs.shape}")
        else:
            raise ValueError(f"Unsupported CPD policy config: {type(config.policy_config)}")
            
        optimizer = _maybe_start_trac(
            optax.adam(learning_rate=config.learning_rate),
            config.use_trac,
            "CPD init",
        )

        policy = TrainState.create(
            apply_fn=policy_net.apply,
            params=policy_net.init(policy_init_key, dummy_obs),
            tx=optimizer,
        )

        return CPD(
            policy=policy,
            key=algorithm_key,
            CPD_config_copy=config,
            env_config_copy=env_config,
            normalize_advantages=config.normalize_advantages,
            target_kl=config.target_kl,
            num_tasks = config.num_tasks,
            gamma = config.gamma,
            distill_loss = config.distill_loss,
            distill_epoch = config.distill_num_epochs,
            test_envs = config.test_envs,
            use_one_hot = config.use_one_hot,
            use_te = config.use_te,
            use_task_one_hot=config.use_task_one_hot,
            policy_kind = type(policy_net).__name__,
            task_embed = None,
            moe_vis = config.moe_vis,
            use_tanh = config.use_tanh,
            use_task_id=config.use_task_id,
            task_router_loss_coef=config.task_router_loss_coef,
            num_experts=getattr(
                getattr(config.policy_config, "network_config", None),
                "num_experts",
                1,
            ),
            _param_mask = None,
        )

    @override
    def sample_action(self, observation: Observation) -> tuple[Self, Action]:
            action, key = _sample_action(self.policy, observation, self.key)
            return self.replace(key=key), jax.device_get(action)

    @override
    def spawn_replay_buffer(
        self,
        env_config: EnvConfig,
        config: OffPolicyTrainingConfig,
        seed: int = 1,
    ):
        del env_config, config, seed
        raise NotImplementedError(
            "CPD trains from a pre-collected distillation dataset instead of "
            "sampling an online replay buffer."
        )

    @override
    def train(
        self,
        config: OffPolicyTrainingConfig,
        envs: GymVectorEnv | None,
        env_config: EnvConfig,
        run_timestamp: str | None = None,
        seed: int = 1,
        track: bool = True,
        checkpoint_manager=None,
        checkpoint_metadata=None,
        buffer_checkpoint=None,
        distillation_dataset: dict[str, Array] | None = None,
        learning_rate: float | None = None,
        batch_size: int | None = None,
        log_frequency: int = 100,
        save_frequency: int = 0,
        plateau_threshold: float = 0.0,
        plateau_patience: int = 3,
        plateau_scale: float = 0.1,
        checkpoint_fn: Callable[[Self, float], None] | None = None,
        eval_frequency: int = 0,
        eval_fn: Callable[[Self, float], None] | None = None,
        warmup_step: int = 0,
        post_warmup_freeze: Literal["gating", "unfreeze"] = "gating",
        old_num_experts: int | None = None,
        current_target_experts: list[int] | tuple[int, ...] | None = None,
    ) -> Self:
        del envs, env_config, run_timestamp
        del checkpoint_manager, checkpoint_metadata, buffer_checkpoint
        if distillation_dataset is None:
            raise ValueError("CPD.train requires a pre-collected distillation_dataset.")

        lr = self.CPD_config_copy.learning_rate if learning_rate is None else learning_rate
        bsz = config.batch_size if batch_size is None else batch_size

        return self.update(
            distillation_dataset,
            learning_rate=lr,
            batch_size=bsz,
            wandb_enabled=track,
            max_update_steps=config.total_steps,
            log_frequency=log_frequency,
            save_frequency=save_frequency,
            eval_frequency=eval_frequency,
            eval_fn=eval_fn,
            plateau_threshold=plateau_threshold,
            plateau_patience=plateau_patience,
            plateau_scale=plateau_scale,
            checkpoint_fn=checkpoint_fn,
            warmup_step=warmup_step,
            post_warmup_freeze=post_warmup_freeze,
            old_num_experts=old_num_experts,
            current_target_experts=current_target_experts,
        )[0]

    def _flatten_regularizer_dataset(
        self,
        distillation_dataset: dict[str, Array],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        raw_observations = jnp.asarray(distillation_dataset["observations"])
        sample_prefix = raw_observations.shape[:-1]

        def flatten_samples(array: Array) -> np.ndarray:
            array = jnp.asarray(array)
            if (
                len(sample_prefix) > 0
                and array.shape[: len(sample_prefix)] == sample_prefix
            ):
                array = jnp.reshape(
                    array,
                    (-1, *array.shape[len(sample_prefix):]),
                )
            elif array.ndim > 2:
                array = jnp.reshape(array, (-1, array.shape[-1]))
            return np.asarray(jax.device_get(array))

        observations = flatten_samples(raw_observations).astype(np.float32)
        teacher_means = flatten_samples(
            distillation_dataset["action_means"]
        ).astype(np.float32)
        task_ids = distillation_dataset.get(
            "task_ids",
            distillation_dataset.get("task_id", None),
        )
        flat_task_ids = None
        if task_ids is not None:
            flat_task_ids = np.asarray(jax.device_get(jnp.asarray(task_ids))).reshape((-1,))
            if flat_task_ids.shape[0] != observations.shape[0]:
                repeat = max(
                    1,
                    int(np.ceil(observations.shape[0] / max(1, flat_task_ids.shape[0]))),
                )
                flat_task_ids = np.repeat(flat_task_ids, repeat)[: observations.shape[0]]
            flat_task_ids = flat_task_ids.astype(np.int32)
        return observations, teacher_means, flat_task_ids

    def _estimate_ewc_fisher(
        self,
        distillation_dataset: dict[str, Array],
        max_samples: int,
        batch_size: int,
        fisher_floor: float,
        seed: int,
    ):
        observations, _, task_ids = self._flatten_regularizer_dataset(
            distillation_dataset
        )
        total_size = int(observations.shape[0])
        if total_size <= 0:
            return jax.tree_util.tree_map(jnp.zeros_like, self.policy.params)

        sample_count = min(max(1, int(max_samples)), total_size)
        batch_size = max(1, int(batch_size))
        rng = np.random.default_rng(seed)
        selected = rng.choice(total_size, size=sample_count, replace=False)
        params = self.policy.params
        apply_fn = self.policy.apply_fn
        policy_kind = self.policy_kind
        dropout_key = self.stats.get("dropout_key", jax.random.PRNGKey(42))
        fisher_sum = jax.tree_util.tree_map(jnp.zeros_like, params)
        fisher_weight = 0.0

        @jax.jit
        def fisher_batch(
            current_params: FrozenDict,
            obs_batch: Array,
            task_ids_batch: Array,
            sample_weights: Array,
        ):
            def single_fisher(
                loss_params: FrozenDict,
                obs_sample: Array,
                task_id_sample: Array,
                sample_weight: Array,
            ):
                rngs = {"dropout": dropout_key}
                obs_sample = obs_sample[None, ...]
                sample_weight = sample_weight.reshape((1,))
                if policy_kind == "BRMoEPolicy":
                    dist, _ = apply_fn(
                        loss_params,
                        obs_sample,
                        task_ids=task_id_sample.reshape((1,)),
                        deterministic=True,
                        rngs=rngs,
                    )
                elif policy_kind == "SeqTransformerPolicy":
                    dist, _ = apply_fn(
                        loss_params,
                        obs_sample,
                        deterministic=True,
                        sample_weights=sample_weight,
                        rngs=rngs,
                    )
                else:
                    dist, _ = apply_fn(
                        loss_params,
                        obs_sample,
                        deterministic=True,
                        rngs=rngs,
                    )

                # EWC uses the diagonal Fisher of the policy's pre-squash
                # Gaussian, rather than the gradient of the distillation error.
                if hasattr(dist, "pre_tanh_mean"):
                    mean = dist.pre_tanh_mean()
                    std = dist.pre_tanh_std()
                else:
                    mean = dist.loc
                    std = dist.scale_diag
                return mean[0], std[0]

            def add_sample_fisher(carry, sample):
                obs_sample, task_id_sample, sample_weight = sample
                mean, std = single_fisher(
                    current_params,
                    obs_sample,
                    task_id_sample,
                    sample_weight,
                )
                mean_grads, std_grads = jax.jacrev(single_fisher)(
                    current_params,
                    obs_sample,
                    task_id_sample,
                    sample_weight,
                )

                def fisher_leaf(mean_grad: Array, std_grad: Array) -> Array:
                    std_shape = (std.shape[0],) + (1,) * (mean_grad.ndim - 1)
                    inverse_variance = 1.0 / (
                        jnp.reshape(std, std_shape) ** 2 + 1e-6
                    )
                    fisher = jnp.sum(
                        inverse_variance
                        * (jnp.square(mean_grad) + 2.0 * jnp.square(std_grad)),
                        axis=0,
                    )
                    fisher = jnp.nan_to_num(
                        fisher,
                        nan=fisher_floor,
                        posinf=fisher_floor,
                        neginf=fisher_floor,
                    )
                    return jnp.maximum(fisher, fisher_floor)

                fisher = jax.tree_util.tree_map(
                    fisher_leaf,
                    mean_grads,
                    std_grads,
                )
                carry = jax.tree_util.tree_map(
                    lambda total, value: total
                    + sample_weight
                    * jnp.nan_to_num(
                        value,
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    ),
                    carry,
                    fisher,
                )
                return carry, None

            batch_fisher, _ = jax.lax.scan(
                add_sample_fisher,
                jax.tree_util.tree_map(jnp.zeros_like, current_params),
                (obs_batch, task_ids_batch, sample_weights),
            )
            return batch_fisher, jnp.sum(sample_weights)

        for start in range(0, sample_count, batch_size):
            batch_indices = selected[start:start + batch_size]
            valid_count = int(batch_indices.shape[0])
            if valid_count < batch_size:
                pad_value = int(batch_indices[0])
                batch_indices = np.concatenate(
                    [
                        batch_indices,
                        np.full(
                            (batch_size - valid_count,),
                            pad_value,
                            dtype=batch_indices.dtype,
                        ),
                    ]
                )
            batch_task_ids = (
                task_ids[batch_indices]
                if task_ids is not None
                else np.zeros((batch_size,), dtype=np.int32)
            )
            weights = np.zeros((batch_size,), dtype=np.float32)
            weights[:valid_count] = 1.0
            batch_fisher, batch_weight = fisher_batch(
                params,
                jnp.asarray(observations[batch_indices]),
                jnp.asarray(batch_task_ids),
                jnp.asarray(weights),
            )
            fisher_sum = jax.tree_util.tree_map(
                lambda total, value: total + value,
                fisher_sum,
                batch_fisher,
            )
            fisher_weight += float(jax.device_get(batch_weight))

        return jax.tree_util.tree_map(
            lambda value: value / max(1.0, fisher_weight),
            fisher_sum,
        )

    def update_continual_regularizer(
        self,
        distillation_dataset: dict[str, Array],
        method: str | None = None,
        max_samples: int | None = None,
        batch_size: int | None = None,
        seed: int = 1,
    ) -> Self:
        method = str(
            method
            or getattr(self.CPD_config_copy, "continual_regularization", "none")
        ).lower()
        if method == "none":
            return self

        stats = dict(self.stats)
        if method == "kl":
            stats["kl_reference_params"] = jax.tree_util.tree_map(
                lambda value: jax.device_get(value),
                self.policy.params,
            )
            print("[CPD regularizer] Saved KL reference model for the next stage.")
            return self.replace(stats=stats)

        if method != "ewc":
            raise ValueError(f"Unsupported continual regularization method: {method}")

        max_samples = (
            int(getattr(self.CPD_config_copy, "ewc_fisher_samples", 4096))
            if max_samples is None
            else int(max_samples)
        )
        batch_size = (
            int(getattr(self.CPD_config_copy, "ewc_fisher_batch_size", 256))
            if batch_size is None
            else int(batch_size)
        )
        fisher_floor = float(
            getattr(self.CPD_config_copy, "ewc_fisher_floor", 1e-5)
        )
        print(
            "[CPD regularizer] Estimating analytic Gaussian Fisher for EWC: "
            f"samples={max_samples}, batch_size={batch_size}, floor={fisher_floor:g}"
        )
        fisher = self._estimate_ewc_fisher(
            distillation_dataset,
            max_samples=max_samples,
            batch_size=batch_size,
            fisher_floor=fisher_floor,
            seed=seed,
        )
        if "ewc_fisher" in stats:
            fisher = jax.tree_util.tree_map(
                lambda old, new: jnp.asarray(old) + jnp.asarray(new),
                stats["ewc_fisher"],
                fisher,
            )
        stats["ewc_fisher"] = jax.tree_util.tree_map(jax.device_get, fisher)
        stats["ewc_reference_params"] = jax.tree_util.tree_map(
            lambda value: jax.device_get(value),
            self.policy.params,
        )
        print("[CPD regularizer] Updated EWC Fisher and reference parameters.")
        return self.replace(stats=stats)

    def reset(self, dones: np.ndarray):
        return None

    def _record_eval_expert_assignments(
        self,
        expert_assignments: Array | None,
        expert_weights: Array | None,
    ) -> None:
        if not self.stats.get("eval_record_expert_assignments", False):
            return
        if expert_assignments is None or expert_weights is None:
            return

        ids = np.asarray(jax.device_get(expert_assignments))
        weights = np.asarray(jax.device_get(expert_weights))
        if ids.ndim < 3:
            return

        num_layers = ids.shape[0]
        num_tasks = int(self.stats.get("current_test_envs", ids.shape[1]))
        max_experts = int(self.stats.get("eval_max_experts", 16))
        counts = self.stats.get("eval_expert_assignment_counts")
        totals = self.stats.get("eval_expert_assignment_totals")
        if (
            counts is None
            or np.asarray(counts).shape != (num_layers, num_tasks, max_experts)
        ):
            counts = np.zeros((num_layers, num_tasks, max_experts), dtype=np.float32)
            totals = np.zeros((num_layers, num_tasks), dtype=np.float32)

        for layer_idx in range(num_layers):
            for task_idx in range(min(num_tasks, ids.shape[1])):
                task_ids = ids[layer_idx, task_idx].reshape(-1).astype(np.int32)
                task_weights = weights[layer_idx, task_idx].reshape(-1)
                valid = (task_ids >= 0) & (task_ids < max_experts)
                if not np.any(valid):
                    continue
                counts[layer_idx, task_idx] += np.bincount(
                    task_ids[valid],
                    weights=task_weights[valid],
                    minlength=max_experts,
                ).astype(np.float32)
                totals[layer_idx, task_idx] += float(np.sum(task_weights[valid]))

        self.stats["eval_expert_assignment_counts"] = counts
        self.stats["eval_expert_assignment_totals"] = totals

    # @override
    # def eval_action(self, observations: Observation) -> Action:
    #     # print(f"[CPD eval_action] observations shape: {observations.shape}")
    #     return jax.device_get(_eval_action(self.policy, observations))
    
    @override
    def eval_action(self, observations: Observation) -> Action:
        if self.policy_kind not in ("SeqTransformerPolicy", "BRMoEPolicy"):
            # print("isn't a sequential model, use normal eval")
            return jax.device_get(_eval_action(self.policy, observations))
        
        # === FOR SEQ TRANFORMER ===
        self.stats['count'] += 1

        if self.use_one_hot:
            zero = np.zeros((observations.shape[0], int(self.test_envs) - int(self.stats['current_test_envs'])), dtype=observations.dtype)
            observations = jnp.concatenate([observations, zero], axis=-1)

        if self.use_te or self.use_task_one_hot:
            processed_observations = []
            for i in range(self.stats['current_test_envs']):
                if self.task_embed:
                    task_vector = np.asarray(self.task_embed[i], dtype=observations.dtype)
                    if self.use_task_one_hot:
                        concatenated_obs = np.concatenate(
                            [observations[i], task_vector],
                            axis=-1,
                        )
                    else:
                        concatenated_obs = np.concatenate(
                            [task_vector, observations[i]],
                            axis=-1,
                        )
                else:
                    dim = (
                        self.CPD_config_copy.task_one_hot_dim
                        if self.use_task_one_hot
                        else self.CPD_config_copy.te_len
                    )
                    task_vector = np.zeros((dim,), dtype=observations.dtype)
                    if self.use_task_one_hot:
                        concatenated_obs = np.concatenate(
                            [observations[i], task_vector],
                            axis=-1,
                        )
                    else:
                        concatenated_obs = np.concatenate(
                            [task_vector, observations[i]],
                            axis=-1,
                        )
                processed_observations.append(concatenated_obs)

            observations = np.array(processed_observations) 

        model_input = jnp.asarray(observations)
        
        dist, aux_info = self.policy.apply_fn(self.policy.params, model_input)
        actions = dist.mode()
        if not self.use_tanh:
            actions = jnp.clip(actions, -1.0, 1.0)
        self._record_eval_expert_assignments(
            aux_info.get("expert_assignments") if aux_info is not None else None,
            aux_info.get("expert_weights") if aux_info is not None else None,
        )

        # if self.stats['count'] %1000 == 0:
        #     print("Has eval for",self.stats['count'] ,"steps")
        actions_np = jax.device_get(actions)

        return actions_np

    @override
    def sample_action_and_aux(
        self, observation: Observation
    ) -> tuple[Self, Action, AuxPolicyOutputs]:
        if self.baseline_type == "mlp":
            action, log_prob, mean, std, value, key = _sample_action_dist_and_value(
                self.policy, self.value_function, observation, self.key
            )
            action, log_prob, mean, std, value = jax.device_get(
                (action, log_prob, mean, std, value)
            )
            aux_outputs = {
                "log_prob": log_prob,
                "mean": mean,
                "std": std,
                "value": value,
            }
        else:
            action, log_prob, mean, std, key = _sample_action_dist(
                self.policy, observation, self.key
            )
            action, log_prob, mean, std = jax.device_get((action, log_prob, mean, std))
            aux_outputs = {
                "log_prob": log_prob,
                "mean": mean,
                "std": std,
            }
        return (
            self.replace(key=key),
            action,
            aux_outputs,
        )

    @override
    def get_num_params(self) -> dict[str, int]:
        return {
            key: sum(x.size for x in jax.tree_util.tree_leaves(p))
            for key, p in self.params.items()
        }
        
    def _legacy_update(
        self,
        distillation_dataset: dict[str, Array],
        learning_rate: float = 3e-4,
        batch_size: int = 256,
    ) -> tuple[Self, LogDict]:
        observations = distillation_dataset["observations"]
        teacher_means = distillation_dataset["action_means"] 
        teacher_stds = distillation_dataset["action_stds"]
        task_ids = distillation_dataset.get("task_id")

        def flatten_samples(array: Array) -> Array:
            array = np.asarray(jax.device_get(array))
            if array.ndim <= 2:
                return array
            return np.reshape(array, (-1, array.shape[-1]))

        observations = flatten_samples(observations)
        teacher_means = flatten_samples(teacher_means)
        teacher_stds = flatten_samples(teacher_stds)
        if self.use_task_id:
            if task_ids is None:
                raise ValueError("CPDConfig.use_task_id=True requires distillation_dataset['task_id'].")
            task_ids = jnp.asarray(task_ids).reshape(-1).astype(jnp.int32)
            if task_ids.shape[0] != observations.shape[0]:
                repeat = max(1, observations.shape[0] // max(1, task_ids.shape[0]))
                task_ids = jnp.repeat(task_ids, repeat)[: observations.shape[0]]
        else:
            task_ids = None

        distill_optimizer = _maybe_start_trac(
            optax.adam(learning_rate),
            self.CPD_config_copy.use_trac,
            "CPD legacy update",
        )

        distill_policy_state = TrainState.create(
            apply_fn=self.policy.apply_fn,
            params=self.policy.params,
            tx=distill_optimizer,
        )

        @jax.jit
        def distill_loss_fn(center_params: FrozenDict, batch: dict) -> tuple[Float[Array, ""], dict]:
            # Teacher's data
            obs_batch = batch["observations"]
            teacher_means_batch = batch["action_means"]
            teacher_stds_batch = batch["action_stds"]

            # Student's data
            center_out = distill_policy_state.apply_fn(center_params, obs_batch)
            center_dist = center_out[0] if isinstance(center_out, tuple) else center_out

            if self.distill_loss == "KL":
                teacher_dist = distrax.MultivariateNormalDiag(
                    loc=teacher_means_batch, scale_diag=teacher_stds_batch
                )
                kl_loss = distrax.Distribution.kl_divergence(teacher_dist, center_dist).mean()
                loss = kl_loss
                return loss, {"losses/distill_kl_loss": kl_loss}
            elif self.distill_loss == "MSE":
                student_means = center_dist.mean()
                loss = jnp.mean((student_means - teacher_means_batch) ** 2)
                return loss, {"losses/distill_mse_loss": loss}

        @jax.jit
        def distill_update_step(
            state: TrainState, batch: dict
        ) -> tuple[TrainState, Float[Array, ""], dict]:
            loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
            (loss, aux_info), grads = loss_and_grad_fn(state.params, batch)
            state = state.apply_gradients(grads=grads)
            return state, loss, aux_info

        total_size = observations.shape[0]
        steps_per_epoch = total_size // batch_size
        if steps_per_epoch == 0:
            steps_per_epoch = 1  # 至少一个步骤
        
        logs = defaultdict(list)

        for epoch in range(self.distill_epoch):
            epoch_loss = 0.0
            for step in range(steps_per_epoch):
                start = step * batch_size
                end = start + batch_size
                if end > total_size:
                    end = total_size
                batch = {
                    "observations": observations[start:end],
                    "action_means": teacher_means[start:end],
                    "action_stds": teacher_stds[start:end]
                }
                distill_policy_state, loss, aux_info = distill_update_step(
                    distill_policy_state, batch
                )
                epoch_loss += loss.item()
                for k, v in aux_info.items():
                    logs[k].append(v)
            
            avg_loss = epoch_loss / steps_per_epoch
            logs["distill/loss"].append(avg_loss)

            if (epoch + 1) % (self.distill_epoch // 4) == 0:
                print(f"Distillation Epoch {epoch + 1}/{self.distill_epoch}, Loss: {avg_loss:.6f}")

        updated_self = self.replace(
            policy=self.policy.replace(params=distill_policy_state.params), 
        )

        # 8. 准备最终的日志
        final_logs = {
            "distill/loss": logs["distill/loss"][-1]
            if logs["distill/loss"]
            else 0.0
        }
        # print(final_logs)
        print("[Total",self.distill_epoch,"epoches]", final_logs)
        return updated_self, final_logs

    def kickstarting(
        self,
        envs: GymVectorEnv,
        num_samples: int = 64,
        sample_strategy: Literal["random", "lhs", "uniform"] = "random",
        onehot_vec: np.ndarray | None = None
    ) -> tuple[dict[str, Array], float]:
        observation_space = envs.observation_space
        action_space = envs.action_space

        # print("obs:", observation_space)
        # print("action:", action_space)
        
        if isinstance(observation_space, gym.spaces.Box):
            # continuous observation space
            trajectory, episode_return = self._sample_observations(
                envs, num_samples, onehot_vec
            )
        elif isinstance(observation_space, gym.spaces.Discrete):
            # discrete observation space
            num_samples = jnp.arange(observation_space.n)
            trajectory = jnp.eye(observation_space.n)[num_samples]
        else:
            raise ValueError(f"Unsupported observation space type: {type(observation_space)}")

        # observations, _ = envs.reset()

        kickstart_dataset = {
            "observations": trajectory["observations"],
            "actions": trajectory["actions"],
            "means" : trajectory["action_means"],
            "stds" : trajectory["action_stds"],
        }
        GREEN = "\033[32m" 
        RESET = "\033[0m"   
        print(f"{GREEN}[CM kickstart] Collected {num_samples} steps. Episode Return (Baseline): {episode_return}{RESET}")
        # print(f"[CM kickstart] Dataset created with obs shape: {kickstart_dataset['observations'].shape}"
        #       f" and actions shape: {kickstart_dataset['actions'].shape}")

        # 3. 返回数据集和更新后的 agent 状态
        return kickstart_dataset, episode_return

    def _sample_observations(
        self,
        # observation_space: gym.spaces.Box,
        envs: GymVectorEnv,
        num_steps: int,
        onehot_vec: np.ndarray | None = None
        # action_std: float = 0.1,
    ) -> tuple[dict, Self]:
        """通过与环境交互来收集真实的轨迹数据。"""
        # print(f"Collecting {num_steps} trajectory steps...")
        if onehot_vec is not None:
            if onehot_vec.ndim == 1:
                onehot_vec = onehot_vec.reshape(1, -1) 

        data = defaultdict(list)
        obs, _ = envs.reset()
        current_key = self.key
        completed_episode_returns = []
        current_episode_rewards = np.zeros(envs.num_envs, dtype=np.float32)

        for i in range(num_steps):
            # 1. 为本次循环准备随机密钥
            current_key, action_key = jax.random.split(current_key)
            # 2. 调用模型的 apply 方法获取动作均值
            if onehot_vec is not None:
                obs = np.concatenate([obs, onehot_vec], axis=1)
            action_dist, _ = self.policy.apply_fn(
                self.policy.params,
                obs,
            )

            # 3. 从分布中获取概率最高的动作（即均值/众数），这是一个确定性操作
            action_jax = action_dist.mode()

            action_mean = action_dist.mode()
            action_std = action_dist.stddev()

            # 4. 将动作从 JAX 设备传输到 CPU
            action_cpu = jax.device_get(action_jax)

            # 5. 与环境交互
            next_obs, reward, terminated, truncated, _ = envs.step(action_cpu)
            done = jnp.logical_or(terminated, truncated)
            # print(reward,done)

            current_episode_rewards += reward
            
            # 检查是否有环境结束，如果有，则记录其总回报并重置计数器
            for env_idx, is_done in enumerate(done):
                if is_done:
                    completed_episode_returns.append(current_episode_rewards[env_idx])
                    current_episode_rewards[env_idx] = 0

            # 6. 存储这一步的轨迹数据
            data["observations"].append(obs)
            data["actions"].append(action_jax)
            data["rewards"].append(reward)
            data["action_means"].append(action_mean)
            data["action_stds"].append(action_std)
            data["next_observations"].append(next_obs)
            data["dones"].append(done)
            
            # 7. 更新观测状态，如果环境结束则重置
            # 注意：向量化环境通常会自动重置，这里的逻辑是为了处理 done 信号
            obs = next_obs

            # if (i + 1) % 2000 == 0:
            #     print(f"  ...collected {i + 1}/{num_steps} steps.")

        # 将收集到的数据列表转换为数组
        for k, v in data.items():
            # 沿第一个维度（步数）堆叠
            data[k] = jnp.stack(v, axis=0)

        if len(completed_episode_returns) > 0:
            mean_return = np.mean(completed_episode_returns)
        else:
            # 如果在收集期间没有回合结束，则返回 0.0 或 np.nan
            mean_return = 0.0 
        # print("Trajectory collection finished.")

        return dict(data), mean_return

    def _sample_observations_for_distillation(
        self, 
        observation_space: gym.Space, 
        num_samples: int
    ) -> Array:
        if isinstance(observation_space, gym.spaces.Box):
            # continuous - sampling
            low = observation_space.low
            high = observation_space.high
            shape = (num_samples,) + observation_space.shape
            
            key, sample_key = jax.random.split(self.key)
            samples = jax.random.uniform(
                sample_key, shape, minval=low, maxval=high
            )
            return samples
        elif isinstance(observation_space, gym.spaces.Discrete):
            # discrete - enum
            num_states = observation_space.n
            samples = jnp.eye(num_states)
            return samples
        else:
            raise ValueError(f"Unsupported observation space: {type(observation_space)}")# 在 CPD 类中添加或修改
    

    def evaluate(
        self,
        # observation_space: gym.spaces.Box,
        envs: GymVectorEnv,
        env_config: EnvConfig,
        current_name: str = "",
        isSeq : bool = False,
        num_episodes : int = 3
    ):
        if env_config.env_id != "custom-mt-envs":
            self.stats['current_test_envs'] = int(re.search(r"\d+", env_config.env_id).group())
        else:
            self.stats['current_test_envs'] = len(env_config.envs_list)
            print(self.stats['current_test_envs'])
            print(env_config.env_id)
            
        mean_success_rate, mean_returns, mean_success_per_task = (
                        env_config.evaluate(envs, self, num_episodes)
                    )
        log_data = {
            "mean_success_rate": mean_success_rate,
            "mean_returns": mean_returns,
            "mean_success_per_task": mean_success_per_task,
        }

        # # 2. 将这个包含所有数据的字典传递给 wandb.log
        # wandb.log(log_data, step=0)
        print(mean_success_rate, mean_returns)
        if type(mean_success_per_task) == dict:
            print("{", end='')
            for key in sorted(mean_success_per_task):
                print(f"'{key}': {mean_success_per_task[key]:.3f}, ", end='')
            print("}")
        # wandb.finish()   

        return mean_success_per_task


    @override
    def update(
        self,
        distillation_dataset: dict[str, Array],
        learning_rate: float = 3e-4,
        batch_size: int = 256,
        replay_dataset: dict[str, dict[str, Array]] | None = None,
        gating_buffer: dict[str, Array] | None = None,
        wandb_enabled: bool = False,
        max_update_steps: int | None = None,
        log_frequency: int = 100,
        save_frequency: int = 0,
        plateau_threshold: float = 0.0,
        plateau_patience: int = 3,
        plateau_scale: float = 0.1,
        checkpoint_fn: Callable[[Self, float], None] | None = None,
        eval_frequency: int = 0,
        eval_fn: Callable[[Self, float], None] | None = None,
        warmup_step: int = 0,
        post_warmup_freeze: Literal["gating", "unfreeze"] = "gating",
        old_num_experts: int | None = None,
        current_target_experts: list[int] | tuple[int, ...] | None = None,
    ) -> tuple[Self, LogDict]:
        raw_observations = jnp.asarray(distillation_dataset["observations"])
        sample_prefix = raw_observations.shape[:-1]
        observations = raw_observations
        teacher_means = distillation_dataset["action_means"]
        teacher_stds = distillation_dataset["action_stds"]
        task_ids = distillation_dataset.get(
            "task_ids",
            distillation_dataset.get("task_id", None),
        )
        is_replay = distillation_dataset.get("is_replay", None)
        router_allowed_expert_mask = distillation_dataset.get(
            "router_allowed_expert_mask",
            None,
        )
        router_target_available = distillation_dataset.get(
            "router_target_available",
            None,
        )

        def flatten_samples(array: Array) -> Array:
            array = jnp.asarray(array)
            if (
                len(sample_prefix) > 0
                and array.shape[: len(sample_prefix)] == sample_prefix
            ):
                return jnp.reshape(
                    array,
                    (-1, *array.shape[len(sample_prefix):]),
                )
            if array.ndim <= 2:
                return array
            return jnp.reshape(array, (-1, array.shape[-1]))

        observations = flatten_samples(observations)
        teacher_means = flatten_samples(teacher_means)
        teacher_stds = flatten_samples(teacher_stds)
        if task_ids is not None:
            task_ids = jnp.asarray(task_ids).reshape((-1,))
        if is_replay is None:
            is_replay = jnp.zeros((observations.shape[0],), dtype=jnp.float32)
        else:
            is_replay = jnp.asarray(is_replay).reshape((-1,)).astype(jnp.float32)
        num_router_blocks = int(
            getattr(
                getattr(self.CPD_config_copy, "policy_config", None),
                "block_depth",
                1,
            )
        )
        if router_allowed_expert_mask is None:
            router_allowed_expert_mask = jnp.zeros(
                (observations.shape[0], num_router_blocks, int(self.num_experts)),
                dtype=jnp.float32,
            )
        else:
            router_allowed_expert_mask = flatten_samples(
                router_allowed_expert_mask
            ).astype(jnp.float32)
        if router_target_available is None:
            router_target_available = jnp.zeros(
                (observations.shape[0],),
                dtype=jnp.float32,
            )
        else:
            router_target_available = flatten_samples(
                router_target_available
            ).reshape((-1,)).astype(jnp.float32)

        current_target_mask_np = np.zeros(
            (num_router_blocks, int(self.num_experts)),
            dtype=np.float32,
        )
        for expert in current_target_experts or []:
            expert = int(expert)
            if 0 <= expert < int(self.num_experts):
                current_target_mask_np[:, expert] = 1.0
        current_target_mask = jnp.asarray(current_target_mask_np, dtype=jnp.float32)
        current_target_available = jnp.asarray(
            1.0 if np.any(current_target_mask_np) else 0.0,
            dtype=jnp.float32,
        )
        router_replay_loss_coef = float(
            getattr(self.CPD_config_copy, "router_replay_loss_coef", 0.0)
        )
        router_current_target_loss_coef = float(
            getattr(self.CPD_config_copy, "router_current_target_loss_coef", 0.0)
        )

        if 'dropout_key' not in self.stats:
            self.stats['dropout_key'] = jax.random.PRNGKey(42)

        if 'aux_loss_coef' not in self.stats:
            self.stats['aux_loss_coef'] = float(
                getattr(self.CPD_config_copy, "aux_loss_coef", 0.1)
            )

        if 'reg_loss_coef' not in self.stats:
            self.stats['reg_loss_coef'] = 0.00001
        # --- 打印点 1: 打印原始数据形状 ---
        # print("--- 1. 原始数据形状 ---")
        # print(f"Observations shape: {observations.shape}")
        # print(f"Teacher Means shape: {teacher_means.shape}")
        # print(f"Teacher Stds shape: {teacher_stds.shape}")
        # print("-" * 20)

        # Weight decay independently updates parameters even when their gradient is
        # masked to zero. Plain Adam therefore gives genuinely frozen parameters.
        distill_optimizer = _maybe_start_trac(
            optax.adam(learning_rate=learning_rate),
            self.CPD_config_copy.use_trac,
            "CPD train",
        )

        distill_policy_state = TrainState.create(
            apply_fn=self.policy.apply_fn,
            params=self.policy.params,
            tx=distill_optimizer,
        )
        orthogonal_projection_enabled = bool(
            getattr(self.CPD_config_copy, "orthogonal_grad_projection", False)
        )
        orthogonal_projection_mask = self._build_orthogonal_projection_mask(
            distill_policy_state.params,
            getattr(
                self.CPD_config_copy,
                "orthogonal_grad_projection_scope",
                "moe",
            ),
        )
        orthogonal_projection_eps = float(
            getattr(
                self.CPD_config_copy,
                "orthogonal_grad_projection_eps",
                1e-8,
            )
        )
        if orthogonal_projection_enabled:
            matched = sum(
                int(np.any(np.asarray(leaf)))
                for leaf in jax.tree_util.tree_leaves(orthogonal_projection_mask)
            )
            print(
                "[CPD train] Orthogonal gradient projection enabled: "
                f"scope={self.CPD_config_copy.orthogonal_grad_projection_scope}, "
                f"matched_param_leaves={matched}."
            )

        continual_regularization_method = str(
            getattr(self.CPD_config_copy, "continual_regularization", "none")
        ).lower()
        ewc_lambda = float(getattr(self.CPD_config_copy, "ewc_lambda", 0.0))
        kl_lambda = float(getattr(self.CPD_config_copy, "kl_lambda", 0.0))
        ewc_reference_params = self.stats.get("ewc_reference_params")
        ewc_fisher = self.stats.get("ewc_fisher")
        kl_reference_params = self.stats.get("kl_reference_params")
        use_ewc_regularization = (
            continual_regularization_method == "ewc"
            and ewc_lambda != 0.0
            and ewc_reference_params is not None
            and ewc_fisher is not None
        )
        use_kl_regularization = (
            continual_regularization_method == "kl"
            and kl_lambda != 0.0
            and kl_reference_params is not None
        )
        if use_ewc_regularization:
            print(f"[CPD train] EWC regularization enabled: lambda={ewc_lambda:g}")
        if use_kl_regularization:
            print(f"[CPD train] KL regularization enabled: lambda={kl_lambda:g}")

        def apply_policy_distribution(
            params: FrozenDict,
            obs_batch: Array,
            task_ids_batch: Array | None,
            sample_weights: Array | None,
        ) -> tuple[distrax.Distribution, dict]:
            rngs = {'dropout': self.stats['dropout_key']}
            if self.policy_kind == "BRMoEPolicy":
                return distill_policy_state.apply_fn(
                    params,
                    obs_batch,
                    task_ids=task_ids_batch,
                    deterministic=True,
                    rngs=rngs,
                )
            if self.policy_kind == "SeqTransformerPolicy":
                return distill_policy_state.apply_fn(
                    params,
                    obs_batch,
                    deterministic=True,
                    sample_weights=sample_weights,
                    rngs=rngs,
                )
            return distill_policy_state.apply_fn(
                params,
                obs_batch,
                deterministic=True,
                rngs=rngs,
            )

        def ewc_penalty(center_params: FrozenDict) -> Array:
            if not use_ewc_regularization:
                return jnp.asarray(0.0, dtype=jnp.float32)
            per_leaf = jax.tree_util.tree_map(
                lambda param, reference, fisher: jnp.sum(
                    jnp.asarray(fisher, dtype=jnp.float32)
                    * jnp.square(jnp.asarray(param) - jnp.asarray(reference))
                ),
                center_params,
                ewc_reference_params,
                ewc_fisher,
            )
            return 0.5 * ewc_lambda * sum(jax.tree_util.tree_leaves(per_leaf))

        @jax.jit
        def distill_loss_fn(center_params: FrozenDict, batch: dict) -> tuple[Float[Array, ""], dict]:
            obs_batch = batch["observations"]
            teacher_means_batch = batch["action_means"]
            teacher_stds_batch = batch["action_stds"]
            task_ids_batch = batch.get("task_ids")
            is_replay_batch = jnp.asarray(batch["is_replay"], dtype=jnp.float32).reshape((-1,))
            router_mask_batch = jnp.asarray(
                batch["router_allowed_expert_mask"],
                dtype=jnp.float32,
            )
            router_available_batch = jnp.asarray(
                batch["router_target_available"],
                dtype=jnp.float32,
            ).reshape((-1,))
            sample_weights = batch.get("sample_weights")
            if sample_weights is None:
                sample_weights = jnp.ones((obs_batch.shape[0],), dtype=jnp.float32)
            else:
                sample_weights = jnp.asarray(sample_weights, dtype=jnp.float32).reshape((-1,))

            def weighted_mean(values: Array) -> Array:
                values = jnp.asarray(values)
                return (
                    jnp.sum(values.reshape((-1,)) * sample_weights)
                    / jnp.maximum(jnp.sum(sample_weights), 1e-8)
                )

            # print("Shape of obs_batch entering the model: ", obs_batch.shape)
            center_dist, aux_info = apply_policy_distribution(
                center_params,
                obs_batch,
                task_ids_batch,
                sample_weights,
            )
            aux_loss = aux_info.get("aux_loss", 0.0)
            task_router_loss_raw = aux_info.get("task_router_loss", None)
            task_router_loss_enabled = (
                task_router_loss_raw is not None
                and float(self.task_router_loss_coef) != 0.0
            )
            task_router_loss = (
                jnp.asarray(0.0, dtype=jnp.float32)
                if task_router_loss_raw is None
                else task_router_loss_raw
            )
            expert_assign = aux_info.get("expert_assignments", None)
            expert_weight = aux_info.get("expert_weights", None)
            aux_loss_coefficient = jnp.maximum(
                float(getattr(self.CPD_config_copy, "aux_loss_min_coef", 0.002)),
                self.stats['aux_loss_coef']
                - (
                    jnp.array(self.stats.get('round_step', 0))
                    * float(
                        getattr(
                            self.CPD_config_copy,
                            "aux_loss_decay_per_1000_steps",
                            0.05,
                        )
                    )
                    / 1000
                ),
            )
            task_router_loss_term = self.task_router_loss_coef * task_router_loss
            router_probs = aux_info.get("router_probs", None)
            router_full_balance_loss_coef = float(
                getattr(self.CPD_config_copy, "router_full_balance_loss_coef", 0.0)
            )
            router_task_specialization_loss_coef = float(
                getattr(
                    self.CPD_config_copy,
                    "router_task_specialization_loss_coef",
                    0.0,
                )
            )

            def router_prob_samples() -> Array | None:
                if router_probs is None:
                    return None
                probs = jnp.asarray(router_probs, dtype=jnp.float32)
                probs = jnp.mean(probs, axis=2)
                return jnp.transpose(probs, (1, 0, 2))

            def router_full_balance_loss() -> Array:
                probs = router_prob_samples()
                if probs is None:
                    return jnp.asarray(0.0, dtype=jnp.float32)
                weights = sample_weights.reshape((-1, 1, 1))
                mean_probs = jnp.sum(probs * weights, axis=0) / jnp.maximum(
                    jnp.sum(sample_weights),
                    1e-8,
                )
                num_experts = probs.shape[-1]
                uniform = jnp.full_like(mean_probs, 1.0 / num_experts)
                return jnp.mean(jnp.sum((mean_probs - uniform) ** 2, axis=-1) * num_experts)

            def router_task_specialization_loss() -> Array:
                probs = router_prob_samples()
                if probs is None or task_ids_batch is None:
                    return jnp.asarray(0.0, dtype=jnp.float32)
                num_tasks = int(
                    getattr(
                        self.CPD_config_copy,
                        "router_task_specialization_num_tasks",
                        0,
                    )
                )
                if num_tasks <= 1:
                    num_tasks = max(1, int(self.num_tasks))
                if num_tasks <= 1:
                    return jnp.asarray(0.0, dtype=jnp.float32)
                safe_task_ids = jnp.clip(
                    jnp.asarray(task_ids_batch, dtype=jnp.int32).reshape((-1,)),
                    0,
                    num_tasks - 1,
                )
                task_one_hot = jax.nn.one_hot(
                    safe_task_ids,
                    num_tasks,
                    dtype=jnp.float32,
                )
                task_weights = task_one_hot * sample_weights[:, None]
                task_counts = jnp.sum(task_weights, axis=0)
                task_means = jnp.einsum("bt,ble->tle", task_weights, probs)
                task_means = task_means / jnp.maximum(task_counts[:, None, None], 1e-8)
                present = (task_counts > 0).astype(jnp.float32)
                present_count = jnp.maximum(jnp.sum(present), 1.0)

                eps = 1e-8
                task_entropy = -jnp.sum(
                    task_means * jnp.log(jnp.maximum(task_means, eps)),
                    axis=-1,
                )
                task_entropy = (
                    jnp.sum(task_entropy * present[:, None])
                    / jnp.maximum(present_count * task_entropy.shape[-1], 1.0)
                )
                weights = sample_weights.reshape((-1, 1, 1))
                global_probs = jnp.sum(probs * weights, axis=0) / jnp.maximum(
                    jnp.sum(sample_weights),
                    eps,
                )
                global_entropy = -jnp.sum(
                    global_probs * jnp.log(jnp.maximum(global_probs, eps)),
                    axis=-1,
                )
                global_entropy = jnp.mean(global_entropy)
                return task_entropy - global_entropy

            router_full_balance_loss_value = router_full_balance_loss()
            router_task_specialization_loss_value = router_task_specialization_loss()
            router_full_balance_loss_term = (
                router_full_balance_loss_coef * router_full_balance_loss_value
            )
            router_task_specialization_loss_term = (
                router_task_specialization_loss_coef
                * router_task_specialization_loss_value
            )

            def router_mask_ce_loss(
                mask: Array,
                sample_selector: Array,
            ) -> Array:
                if router_probs is None:
                    return jnp.asarray(0.0, dtype=jnp.float32)
                probs = jnp.asarray(router_probs, dtype=jnp.float32)
                probs = jnp.mean(probs, axis=2)
                probs = jnp.transpose(probs, (1, 0, 2))
                num_experts = probs.shape[-1]
                mask = jnp.asarray(mask, dtype=jnp.float32)
                mask = mask[..., :num_experts]
                block_valid = (jnp.sum(mask, axis=-1) > 0.0).astype(jnp.float32)
                mass = jnp.sum(probs * mask, axis=-1)
                block_loss = -jnp.log(jnp.maximum(mass, 1e-8)) * block_valid
                sample_loss = (
                    jnp.sum(block_loss, axis=-1)
                    / jnp.maximum(jnp.sum(block_valid, axis=-1), 1.0)
                )
                sample_selector = (
                    jnp.asarray(sample_selector, dtype=jnp.float32).reshape((-1,))
                    * sample_weights
                )
                return (
                    jnp.sum(sample_loss * sample_selector)
                    / jnp.maximum(jnp.sum(sample_selector), 1.0)
                )

            if router_replay_loss_coef != 0.0:
                replay_router_selector = (
                    is_replay_batch
                    * router_available_batch
                    * (jnp.sum(router_mask_batch, axis=(1, 2)) > 0.0).astype(jnp.float32)
                )
                router_replay_loss = router_mask_ce_loss(
                    router_mask_batch,
                    replay_router_selector,
                )
                router_replay_loss_term = router_replay_loss_coef * router_replay_loss
            else:
                router_replay_loss_term = jnp.asarray(0.0, dtype=jnp.float32)

            if router_current_target_loss_coef != 0.0:
                current_mask_batch = jnp.broadcast_to(
                    current_target_mask[None, :, :],
                    (
                        obs_batch.shape[0],
                        current_target_mask.shape[0],
                        current_target_mask.shape[1],
                    ),
                )
                current_router_selector = (
                    (1.0 - is_replay_batch)
                    * current_target_available
                )
                router_current_target_loss = router_mask_ce_loss(
                    current_mask_batch,
                    current_router_selector,
                )
                router_current_target_loss_term = (
                    router_current_target_loss_coef * router_current_target_loss
                )
            else:
                router_current_target_loss_term = jnp.asarray(0.0, dtype=jnp.float32)

            continual_regularization_loss = ewc_penalty(center_params)
            if use_kl_regularization:
                reference_dist, _ = apply_policy_distribution(
                    kl_reference_params,
                    obs_batch,
                    task_ids_batch,
                    sample_weights,
                )
                kl_reg_raw = weighted_mean(
                    distrax.Distribution.kl_divergence(reference_dist, center_dist)
                )
                continual_regularization_loss = kl_lambda * kl_reg_raw

            def add_router_logs(logs: dict, distill_loss_value: Array) -> dict:
                if task_router_loss_enabled:
                    logs["losses/task_router_loss"] = task_router_loss_term
                if router_full_balance_loss_coef != 0.0:
                    logs["losses/router_full_balance_loss"] = router_full_balance_loss_term
                if router_task_specialization_loss_coef != 0.0:
                    logs["losses/router_task_specialization_loss"] = (
                        router_task_specialization_loss_term
                    )
                if router_replay_loss_coef != 0.0:
                    logs["losses/router_replay_loss"] = router_replay_loss_term
                if router_current_target_loss_coef != 0.0:
                    logs["losses/router_current_target_loss"] = (
                        router_current_target_loss_term
                    )
                if use_ewc_regularization or use_kl_regularization:
                    logs["losses/continual_regularization_loss"] = (
                        continual_regularization_loss
                    )
                    logs["losses/continual_regularization_to_distill_ratio"] = (
                        continual_regularization_loss
                        / jnp.maximum(jnp.abs(distill_loss_value), 1e-8)
                    )
                logs["expert_assign"] = (expert_assign, expert_weight)
                return logs

            if self.distill_loss == "KL":
                # print(f"[Sequpdate] teacher dist: {teacher_means_batch.shape}, student dist: {center_dist.mean().shape}")
                teacher_dist = distrax.MultivariateNormalDiag(
                    loc=teacher_means_batch, scale_diag=teacher_stds_batch
                )
                
                kl_loss = weighted_mean(
                    distrax.Distribution.kl_divergence(center_dist, teacher_dist)
                )
                loss = (
                    kl_loss
                    + aux_loss * aux_loss_coefficient
                    + task_router_loss_term
                    + router_full_balance_loss_term
                    + router_task_specialization_loss_term
                    + router_replay_loss_term
                    + router_current_target_loss_term
                    + continual_regularization_loss
                )

                return loss, add_router_logs({
                    "losses/distill_kl_loss": kl_loss, 
                    "losses/aux_loss": aux_loss * aux_loss_coefficient,
                    "losses/aux_loss_raw": aux_loss,
                    "charts/aux_loss_coef": aux_loss_coefficient,
                }, kl_loss)
            elif self.distill_loss == "pureMSE":
                student_means = center_dist.mode()
                mse_loss = weighted_mean(
                    jnp.mean((student_means - teacher_means_batch) ** 2, axis=-1)
                )
                loss = (
                    mse_loss
                    + aux_loss_coefficient * aux_loss
                    + task_router_loss_term
                    + router_full_balance_loss_term
                    + router_task_specialization_loss_term
                    + router_replay_loss_term
                    + router_current_target_loss_term
                    + continual_regularization_loss
                )
                return loss, add_router_logs({
                    "losses/distill_mse_loss": mse_loss,
                    "losses/aux_loss": aux_loss * aux_loss_coefficient, 
                    "losses/aux_loss_raw": aux_loss,
                    "charts/aux_loss_coef": aux_loss_coefficient,
                }, mse_loss)
            elif self.distill_loss == "MSE":
                student_means = center_dist.mode()
                loss = weighted_mean(
                    jnp.mean((student_means - teacher_means_batch) ** 2, axis=-1)
                )
                tmp_loss = loss
                loss = (
                    loss
                    + aux_loss_coefficient * aux_loss
                    + task_router_loss_term
                    + router_full_balance_loss_term
                    + router_task_specialization_loss_term
                    + router_replay_loss_term
                    + router_current_target_loss_term
                    + continual_regularization_loss
                )
                # if ewc_params is not None:
                #     jprint("Loss: {loss}; Aux loss: {aux_loss}; EWC penalty: {ewc_penalty}", 
                #         loss=tmp_loss, aux_loss=aux_loss, ewc_penalty=ewc_penalty
                #     )
                
                return loss, add_router_logs({
                    "losses/distill_mse_loss": tmp_loss,
                    "losses/aux_loss": aux_loss * aux_loss_coefficient,
                    "losses/aux_loss_raw": aux_loss,
                    "charts/aux_loss_coef": aux_loss_coefficient,
                }, tmp_loss)

        # 获取 param_mask（在 JIT 外部）
        param_mask = getattr(self, "_param_mask", None)
        param_mask_for_update = _match_mask_to_params(
            param_mask,
            distill_policy_state.params,
        )
        
        if param_mask is not None:
            print("[Sequpdate] Using param_mask for gradient masking.")

        def replay_loss_fn(center_params: FrozenDict, batch: dict) -> Float[Array, ""]:
            obs_batch = batch["observations"]
            teacher_means_batch = batch["action_means"]
            teacher_stds_batch = batch["action_stds"]
            task_ids_batch = batch.get("task_ids")
            sample_weights = jnp.asarray(batch["is_replay"], dtype=jnp.float32).reshape((-1,))
            rngs = {'dropout': self.stats['dropout_key']}

            if self.policy_kind == "BRMoEPolicy":
                center_dist, _ = distill_policy_state.apply_fn(
                    center_params,
                    obs_batch,
                    task_ids=task_ids_batch,
                    deterministic=True,
                    rngs=rngs,
                )
            else:
                center_dist, _ = distill_policy_state.apply_fn(
                    center_params,
                    obs_batch,
                    deterministic=True,
                    rngs=rngs,
                )

            def weighted_mean(values: Array) -> Array:
                values = jnp.asarray(values)
                return (
                    jnp.sum(values.reshape((-1,)) * sample_weights)
                    / jnp.maximum(jnp.sum(sample_weights), 1e-8)
                )

            if self.distill_loss == "KL":
                teacher_dist = distrax.MultivariateNormalDiag(
                    loc=teacher_means_batch,
                    scale_diag=teacher_stds_batch,
                )
                replay_loss = weighted_mean(
                    distrax.Distribution.kl_divergence(center_dist, teacher_dist)
                )
            else:
                replay_loss = weighted_mean(
                    jnp.mean((center_dist.mode() - teacher_means_batch) ** 2, axis=-1)
                )
            return jnp.where(jnp.sum(sample_weights) > 0.0, replay_loss, 0.0)

        def replay_weighted_losses(center_params: FrozenDict, batch: dict) -> tuple[Array, Array]:
            obs_batch = batch["observations"]
            teacher_means_batch = batch["action_means"]
            teacher_stds_batch = batch["action_stds"]
            task_ids_batch = batch.get("task_ids")
            sample_weights = jnp.asarray(batch["is_replay"], dtype=jnp.float32).reshape((-1,))
            rngs = {'dropout': self.stats['dropout_key']}

            if self.policy_kind == "BRMoEPolicy":
                center_dist, _ = distill_policy_state.apply_fn(
                    center_params,
                    obs_batch,
                    task_ids=task_ids_batch,
                    deterministic=True,
                    rngs=rngs,
                )
            else:
                center_dist, _ = distill_policy_state.apply_fn(
                    center_params,
                    obs_batch,
                    deterministic=True,
                    rngs=rngs,
                )

            if self.distill_loss == "KL":
                teacher_dist = distrax.MultivariateNormalDiag(
                    loc=teacher_means_batch,
                    scale_diag=teacher_stds_batch,
                )
                values = distrax.Distribution.kl_divergence(center_dist, teacher_dist)
            else:
                values = jnp.mean(
                    (center_dist.mode() - teacher_means_batch) ** 2,
                    axis=-1,
                )
            return values.reshape((-1,)) * sample_weights, sample_weights

        def tree_dot(a, b, mask) -> Array:
            leaves = jax.tree_util.tree_map(
                lambda x, y, m: jnp.sum(jnp.asarray(x) * jnp.asarray(y) * jnp.asarray(m)),
                a,
                b,
                mask,
            )
            return sum(jax.tree_util.tree_leaves(leaves))

        def project_grads(grads, replay_grads, batch: dict):
            replay_weight = jnp.sum(batch["is_replay"])
            numerator = tree_dot(grads, replay_grads, orthogonal_projection_mask)
            denominator = (
                tree_dot(replay_grads, replay_grads, orthogonal_projection_mask)
                + orthogonal_projection_eps
            )
            coefficient = jnp.where(
                (replay_weight > 0.0) & (numerator < 0.0),
                numerator / denominator,
                0.0,
            )
            return jax.tree_util.tree_map(
                lambda grad, replay_grad, mask: grad - coefficient * replay_grad * mask,
                grads,
                replay_grads,
                orthogonal_projection_mask,
            )

        def maybe_project_grads(grads, params, batch: dict, mask=None):
            if not orthogonal_projection_enabled:
                return grads
            replay_grads = jax.grad(replay_loss_fn)(params, batch)
            if mask is not None:
                replay_grads = jax.tree_util.tree_map(
                    lambda grad, mask_value: grad * mask_value,
                    replay_grads,
                    mask,
                )
            return project_grads(grads, replay_grads, batch)

        def expert_assignment_counts_jax(expert_ids):
            if expert_ids is None:
                return None
            ids = jnp.asarray(expert_ids, dtype=jnp.int32)
            ids = ids.reshape((ids.shape[0], -1))

            def count_block(block_ids):
                valid = (block_ids >= 0) & (block_ids < int(self.num_experts))
                safe_ids = jnp.where(valid, block_ids, int(self.num_experts))
                counts = jnp.bincount(
                    safe_ids,
                    length=int(self.num_experts) + 1,
                )[: int(self.num_experts)]
                return counts.astype(jnp.float32)

            return jax.vmap(count_block)(ids)

        def expert_counts_from_aux(aux_info):
            expert_ids, _ = aux_info["expert_assign"]
            return expert_assignment_counts_jax(expert_ids)

        def loss_only_aux(aux_info):
            return {key: value for key, value in aux_info.items() if key != "expert_assign"}

        @jax.jit
        def distill_update_step_masked(
            state: TrainState, batch: dict, mask: dict
        ) -> tuple[TrainState, Float[Array, ""], dict]:
            loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
            (loss, aux_info), grads = loss_and_grad_fn(state.params, batch)
            # Match the mask pytree to the current TrainState param container.
            grads = jax.tree_util.tree_map(lambda g, m: g * m, grads, mask)
            grads = maybe_project_grads(grads, state.params, batch, mask)
            state = state.apply_gradients(grads=grads)
            return state, loss, loss_only_aux(aux_info), expert_counts_from_aux(aux_info)

        @jax.jit
        def distill_update_step_masked_logged(
            state: TrainState, batch: dict, mask: dict
        ) -> tuple[TrainState, Float[Array, ""], dict]:
            loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
            (loss, aux_info), grads = loss_and_grad_fn(state.params, batch)
            grads = jax.tree_util.tree_map(lambda g, m: g * m, grads, mask)
            grads = maybe_project_grads(grads, state.params, batch, mask)
            state = state.apply_gradients(grads=grads)
            return state, loss, loss_only_aux(aux_info), aux_info["expert_assign"]

        @jax.jit
        def distill_update_step_unmasked(
            state: TrainState, batch: dict
        ) -> tuple[TrainState, Float[Array, ""], dict]:
            loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
            (loss, aux_info), grads = loss_and_grad_fn(state.params, batch)
            grads = maybe_project_grads(grads, state.params, batch)
            state = state.apply_gradients(grads=grads)
            return state, loss, loss_only_aux(aux_info), expert_counts_from_aux(aux_info)

        @jax.jit
        def distill_update_step_unmasked_logged(
            state: TrainState, batch: dict
        ) -> tuple[TrainState, Float[Array, ""], dict]:
            loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
            (loss, aux_info), grads = loss_and_grad_fn(state.params, batch)
            grads = maybe_project_grads(grads, state.params, batch)
            state = state.apply_gradients(grads=grads)
            return state, loss, loss_only_aux(aux_info), aux_info["expert_assign"]

        @partial(jax.pmap, axis_name="devices")
        def distill_update_step_masked_pmap(
            state: TrainState, batch: dict, mask: dict
        ) -> tuple[TrainState, Float[Array, ""], dict]:
            loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
            (loss, aux_info), grads = loss_and_grad_fn(state.params, batch)
            grads = jax.tree_util.tree_map(lambda g, m: g * m, grads, mask)
            grads = jax.lax.pmean(grads, axis_name="devices")
            if orthogonal_projection_enabled:
                def global_replay_loss_fn(params):
                    weighted_losses, sample_weights = replay_weighted_losses(params, batch)
                    global_weight = jax.lax.psum(
                        jnp.sum(sample_weights),
                        axis_name="devices",
                    )
                    return (
                        jnp.sum(weighted_losses)
                        / jnp.maximum(global_weight, 1e-8)
                    )

                replay_grads = jax.grad(global_replay_loss_fn)(state.params)
                replay_grads = jax.tree_util.tree_map(
                    lambda g, m: g * m,
                    replay_grads,
                    mask,
                )
                replay_grads = jax.lax.psum(replay_grads, axis_name="devices")
                replay_batch = {
                    "is_replay": jax.lax.pmean(batch["is_replay"], axis_name="devices"),
                }
                grads = project_grads(grads, replay_grads, replay_batch)
            loss = jax.lax.pmean(loss, axis_name="devices")
            state = state.apply_gradients(grads=grads)
            counts = expert_counts_from_aux(aux_info)
            counts = None if counts is None else jax.lax.psum(counts, axis_name="devices")
            return state, loss, loss_only_aux(aux_info), counts

        @partial(jax.pmap, axis_name="devices")
        def distill_update_step_masked_pmap_logged(
            state: TrainState, batch: dict, mask: dict
        ) -> tuple[TrainState, Float[Array, ""], dict]:
            loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
            (loss, aux_info), grads = loss_and_grad_fn(state.params, batch)
            grads = jax.tree_util.tree_map(lambda g, m: g * m, grads, mask)
            grads = jax.lax.pmean(grads, axis_name="devices")
            if orthogonal_projection_enabled:
                def global_replay_loss_fn(params):
                    weighted_losses, sample_weights = replay_weighted_losses(params, batch)
                    global_weight = jax.lax.psum(
                        jnp.sum(sample_weights),
                        axis_name="devices",
                    )
                    return (
                        jnp.sum(weighted_losses)
                        / jnp.maximum(global_weight, 1e-8)
                    )

                replay_grads = jax.grad(global_replay_loss_fn)(state.params)
                replay_grads = jax.tree_util.tree_map(
                    lambda g, m: g * m,
                    replay_grads,
                    mask,
                )
                replay_grads = jax.lax.psum(replay_grads, axis_name="devices")
                replay_batch = {
                    "is_replay": jax.lax.pmean(batch["is_replay"], axis_name="devices"),
                }
                grads = project_grads(grads, replay_grads, replay_batch)
            loss = jax.lax.pmean(loss, axis_name="devices")
            state = state.apply_gradients(grads=grads)
            return state, loss, loss_only_aux(aux_info), aux_info["expert_assign"]

        @partial(jax.pmap, axis_name="devices")
        def distill_update_step_unmasked_pmap(
            state: TrainState, batch: dict
        ) -> tuple[TrainState, Float[Array, ""], dict]:
            loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
            (loss, aux_info), grads = loss_and_grad_fn(state.params, batch)
            grads = jax.lax.pmean(grads, axis_name="devices")
            if orthogonal_projection_enabled:
                def global_replay_loss_fn(params):
                    weighted_losses, sample_weights = replay_weighted_losses(params, batch)
                    global_weight = jax.lax.psum(
                        jnp.sum(sample_weights),
                        axis_name="devices",
                    )
                    return (
                        jnp.sum(weighted_losses)
                        / jnp.maximum(global_weight, 1e-8)
                    )

                replay_grads = jax.grad(global_replay_loss_fn)(state.params)
                replay_grads = jax.lax.psum(replay_grads, axis_name="devices")
                replay_batch = {
                    "is_replay": jax.lax.pmean(batch["is_replay"], axis_name="devices"),
                }
                grads = project_grads(grads, replay_grads, replay_batch)
            loss = jax.lax.pmean(loss, axis_name="devices")
            state = state.apply_gradients(grads=grads)
            counts = expert_counts_from_aux(aux_info)
            counts = None if counts is None else jax.lax.psum(counts, axis_name="devices")
            return state, loss, loss_only_aux(aux_info), counts

        @partial(jax.pmap, axis_name="devices")
        def distill_update_step_unmasked_pmap_logged(
            state: TrainState, batch: dict
        ) -> tuple[TrainState, Float[Array, ""], dict]:
            loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
            (loss, aux_info), grads = loss_and_grad_fn(state.params, batch)
            grads = jax.lax.pmean(grads, axis_name="devices")
            if orthogonal_projection_enabled:
                def global_replay_loss_fn(params):
                    weighted_losses, sample_weights = replay_weighted_losses(params, batch)
                    global_weight = jax.lax.psum(
                        jnp.sum(sample_weights),
                        axis_name="devices",
                    )
                    return (
                        jnp.sum(weighted_losses)
                        / jnp.maximum(global_weight, 1e-8)
                    )

                replay_grads = jax.grad(global_replay_loss_fn)(state.params)
                replay_grads = jax.lax.psum(replay_grads, axis_name="devices")
                replay_batch = {
                    "is_replay": jax.lax.pmean(batch["is_replay"], axis_name="devices"),
                }
                grads = project_grads(grads, replay_grads, replay_batch)
            loss = jax.lax.pmean(loss, axis_name="devices")
            state = state.apply_gradients(grads=grads)
            return state, loss, loss_only_aux(aux_info), aux_info["expert_assign"]

        num_update_devices = min(jax.local_device_count(), 4)
        use_parallel_update = num_update_devices > 1
        update_devices = jax.local_devices()[:num_update_devices]
        batch_size_is_global = bool(
            self.stats.get("distill_batch_size_is_global", False)
        )
        if use_parallel_update and batch_size_is_global:
            per_device_batch_size = int(np.ceil(batch_size / num_update_devices))
            global_batch_size = per_device_batch_size * num_update_devices
        else:
            per_device_batch_size = batch_size
            global_batch_size = (
                batch_size * num_update_devices if use_parallel_update else batch_size
            )
        parallel_policy_state = None
        parallel_param_mask = None
        if use_parallel_update:
            parallel_policy_state = jax.device_put_replicated(
                distill_policy_state,
                update_devices,
            )
            if param_mask_for_update is not None:
                parallel_param_mask = jax.device_put_replicated(
                    param_mask_for_update,
                    update_devices,
                )
            print(
                f"[CPD train] Using pmap on {num_update_devices} GPU(s): "
                f"per_device_batch={per_device_batch_size}, global_batch={global_batch_size}"
            )
        else:
            print(
                f"[CPD train] Using single GPU/CPU jit update: batch_size={global_batch_size}"
            )

        def shard_batch(batch: dict) -> dict:
            sharded = {}
            for key, value in batch.items():
                if value is None:
                    sharded[key] = None
                    continue
                sharded[key] = value.reshape(
                    (num_update_devices, per_device_batch_size, *value.shape[1:])
                )
            return sharded

        def block_until_ready_tree(tree):
            def block(value):
                if value is None:
                    return None
                if hasattr(value, "block_until_ready"):
                    return value.block_until_ready()
                return value

            return jax.tree_util.tree_map(block, tree)

        def put_batch_on_devices(batch: dict) -> dict:
            if use_parallel_update:
                return {
                    key: (
                        None
                        if value is None
                        else jax.device_put_sharded(
                            [value[i] for i in range(num_update_devices)],
                            update_devices,
                        )
                    )
                    for key, value in batch.items()
                }
            return {
                key: None if value is None else jax.device_put(value, update_devices[0])
                for key, value in batch.items()
            }

        def first_device_value(value):
            try:
                return value[0]
            except (TypeError, IndexError):
                return value

        def unreplicate_tree(tree):
            return jax.tree_util.tree_map(first_device_value, tree)

        def state_for_eval() -> TrainState:
            if parallel_policy_state is None:
                return distill_policy_state
            return distill_policy_state.replace(
                params=unreplicate_tree(parallel_policy_state.params),
                opt_state=unreplicate_tree(parallel_policy_state.opt_state),
            )

        total_size = observations.shape[0]
        sample_envs = 1
        key = self.key
        logs = defaultdict(list)
        rng = np.random.default_rng(int(jax.device_get(key[0])))

        epoch_ordered_batches = bool(
            self.stats.get("distill_epoch_ordered_batches", False)
        )
        distill_num_epochs = int(self.stats.get("distill_num_epochs", 1))
        updates_per_epoch = int(np.ceil(total_size / max(1, global_batch_size)))
        if epoch_ordered_batches:
            total_update_steps = max(1, distill_num_epochs) * max(1, updates_per_epoch)
            print(
                f"[CPD train] Epoch mode enabled: epochs={distill_num_epochs}, "
                f"updates_per_epoch={updates_per_epoch}, "
                f"total_update_steps={total_update_steps}"
            )
        else:
            total_update_steps = (
                max_update_steps // max(1, sample_envs)
                if max_update_steps is not None
                else self.distill_epoch
            )


        update_steps_done = 0
        warmup_switched = warmup_step <= 0
        last_logged_mse_loss: float | None = None
        plateau_count = 0
        plateau_applied = False
        train_start_time = time.time()
        recent_losses = []
        sample_time_accum = 0.0
        transfer_time_accum = 0.0
        update_time_accum = 0.0
        valid_samples_accum = 0
        log_window_updates = 0
        stage_assignment_counts = None
        epoch_index = 0
        epoch_cursor = 0
        epoch_indices = rng.permutation(total_size)
        epoch_start_time = time.time()

        def run_checkpoint(
            state: TrainState,
            current_mask: FrozenDict | None,
            checkpoint_progress: int,
        ) -> None:
            if checkpoint_fn is None:
                return
            current_model = self.replace(
                policy=self.policy.replace(params=state.params),
                key=key,
                _param_mask=current_mask,
            )
            # In epoch mode the public checkpoint label is the completed epoch,
            # while ``self.stats['step']`` remains the cumulative optimizer step.
            checkpoint_fn(current_model, float(checkpoint_progress))

        def run_evaluation(
            state: TrainState,
            current_mask: FrozenDict | None,
            progress: int,
        ) -> None:
            if eval_fn is None:
                return
            current_model = self.replace(
                policy=self.policy.replace(params=state.params),
                key=key,
                _param_mask=current_mask,
            )
            eval_fn(current_model, float(progress))

        print(
            f"[CPD train] buffer_size={total_size}, sample_envs={sample_envs}, "
            f"per_device_batch={per_device_batch_size}, global_batch={global_batch_size}, "
            f"update_steps={total_update_steps}"
        )

        def next_batch_indices() -> tuple[np.ndarray, np.ndarray, bool]:
            nonlocal epoch_index, epoch_cursor, epoch_indices
            if not epoch_ordered_batches:
                replace = total_size < global_batch_size
                indices = rng.choice(
                    total_size,
                    size=global_batch_size,
                    replace=replace,
                )
                weights = np.ones((global_batch_size,), dtype=np.float32)
                return indices, weights, False

            if epoch_cursor >= total_size:
                epoch_index += 1
                epoch_cursor = 0
                epoch_indices = rng.permutation(total_size)

            end = min(total_size, epoch_cursor + global_batch_size)
            indices = epoch_indices[epoch_cursor:end]
            valid_count = int(indices.shape[0])
            epoch_cursor = end
            epoch_finished = epoch_cursor >= total_size
            if valid_count < global_batch_size:
                pad_size = global_batch_size - valid_count
                pad_value = int(indices[0]) if valid_count > 0 else 0
                indices = np.concatenate(
                    [
                        indices,
                        np.full((pad_size,), pad_value, dtype=indices.dtype),
                    ],
                    axis=0,
                )
            weights = np.zeros((global_batch_size,), dtype=np.float32)
            weights[:valid_count] = 1.0
            return indices, weights, epoch_finished

        for update_step in range(total_update_steps):
            sample_start_time = time.time()
            batch_indices, batch_sample_weights, epoch_finished = next_batch_indices()
            batch_obs = observations[batch_indices]
            batch_means = teacher_means[batch_indices]
            batch_stds = teacher_stds[batch_indices]
            batch_task_ids = task_ids[batch_indices] if task_ids is not None else None
            batch_is_replay = is_replay[batch_indices]
            batch_is_replay = jnp.where(
                jnp.asarray(batch_sample_weights) > 0.0,
                batch_is_replay,
                0.0,
            )
            batch_router_mask = router_allowed_expert_mask[batch_indices]
            batch_router_available = router_target_available[batch_indices]
            dropout_key, new_dropout_key = jax.random.split(self.stats['dropout_key'])

            batch = {
                "observations": batch_obs,
                "action_means": batch_means,
                "action_stds": batch_stds,
                "task_ids": batch_task_ids,
                "is_replay": batch_is_replay,
                "router_allowed_expert_mask": batch_router_mask,
                "router_target_available": batch_router_available,
                "sample_weights": jnp.asarray(batch_sample_weights, dtype=jnp.float32),
                "gating_targets": None,
            }

            if gating_buffer is not None and self.distill_loss == "gatingRegMSE":
                gating_obs = gating_buffer["observations"]
                gating_scores = gating_buffer["gate_scores"]
                gating_indices = rng.choice(
                    len(gating_obs),
                    size=min(global_batch_size, len(gating_obs)),
                    replace=len(gating_obs) < global_batch_size,
                )
                batch["gating_obs"] = gating_obs[gating_indices]
                batch["gating_targets"] = gating_scores[gating_indices]
            if use_parallel_update:
                batch = shard_batch(batch)
            sample_time_accum += time.time() - sample_start_time
            valid_samples_accum += int(np.sum(batch_sample_weights))

            transfer_start_time = time.time()
            batch = put_batch_on_devices(batch)
            block_until_ready_tree(batch)
            transfer_time_accum += time.time() - transfer_start_time

            if 'step' not in self.stats:
                self.stats['step'] = 0
            if 'round_step' not in self.stats:
                self.stats['round_step'] = 0

            if (
                not warmup_switched
                and update_steps_done >= warmup_step
                and old_num_experts is not None
            ):
                current_state = state_for_eval()
                current_model = self.replace(
                    policy=self.policy.replace(params=current_state.params),
                    key=key,
                )
                if post_warmup_freeze == "gating":
                    current_model = current_model.freeze_params(
                        type="gating",
                        old_num_experts=old_num_experts,
                    )
                    print(
                        "\033[1;33m[CPD train] Warmup finished; freezing router only.\033[0m"
                    )
                else:
                    current_model = current_model.freeze_params(type="unfreeze")
                    print(
                        "\033[1;33m[CPD train] Warmup finished; unfreezing all parameters.\033[0m"
                    )
                param_mask = getattr(current_model, "_param_mask", None)
                param_mask_for_update = _match_mask_to_params(
                    param_mask,
                    current_state.params,
                )
                if use_parallel_update:
                    parallel_param_mask = (
                        jax.device_put_replicated(
                            param_mask_for_update,
                            update_devices,
                        )
                        if param_mask_for_update is not None
                        else None
                    )
                warmup_switched = True

            update_start_time = time.time()
            log_expert_assign = None
            log_expert_weight = None
            log_batch_task_ids = batch_task_ids
            step_after_update = int(self.stats.get("step", 0)) + 1
            local_step_after_update = update_steps_done + 1
            needs_raw_expert_assign = (
                wandb_enabled
                and (
                    (
                        epoch_ordered_batches
                        and local_step_after_update % max(1, updates_per_epoch) == 0
                    )
                    or (
                        not epoch_ordered_batches
                        and step_after_update % max(1, log_frequency) == 0
                    )
                    or (
                        self.moe_vis
                        and int(self.stats.get("step", 0)) % 100 == 0
                    )
                )
            )
            if use_parallel_update:
                if parallel_param_mask is not None:
                    if needs_raw_expert_assign:
                        parallel_policy_state, loss, aux_info, (expert_assign, expert_weight) = distill_update_step_masked_pmap_logged(
                            parallel_policy_state,
                            batch,
                            parallel_param_mask,
                        )
                        assignment_counts = None
                    else:
                        parallel_policy_state, loss, aux_info, assignment_counts = distill_update_step_masked_pmap(
                            parallel_policy_state,
                            batch,
                            parallel_param_mask,
                        )
                        expert_assign = None
                        expert_weight = None
                else:
                    if needs_raw_expert_assign:
                        parallel_policy_state, loss, aux_info, (expert_assign, expert_weight) = distill_update_step_unmasked_pmap_logged(
                            parallel_policy_state,
                            batch,
                        )
                        assignment_counts = None
                    else:
                        parallel_policy_state, loss, aux_info, assignment_counts = distill_update_step_unmasked_pmap(
                            parallel_policy_state,
                            batch,
                        )
                        expert_assign = None
                        expert_weight = None
                loss = first_device_value(jax.block_until_ready(loss))
                aux_info = jax.tree_util.tree_map(first_device_value, aux_info)
                if needs_raw_expert_assign:
                    log_expert_assign = expert_assign
                    log_expert_weight = expert_weight
                    expert_assign = first_device_value(expert_assign)
                    expert_weight = first_device_value(expert_weight)
                    assignment_counts = self._expert_assignment_counts(
                        log_expert_assign,
                        self.num_experts,
                    )
                elif assignment_counts is not None:
                    assignment_counts = np.asarray(
                        jax.device_get(first_device_value(assignment_counts))
                    )
            elif param_mask_for_update is not None:
                if needs_raw_expert_assign:
                    distill_policy_state, loss, aux_info, (expert_assign, expert_weight) = distill_update_step_masked_logged(
                        distill_policy_state,
                        batch,
                        param_mask_for_update,
                    )
                    assignment_counts = None
                else:
                    distill_policy_state, loss, aux_info, assignment_counts = distill_update_step_masked(
                        distill_policy_state,
                        batch,
                        param_mask_for_update,
                    )
                    expert_assign = None
                    expert_weight = None
                loss = jax.block_until_ready(loss)
                if needs_raw_expert_assign:
                    log_expert_assign = expert_assign
                    log_expert_weight = expert_weight
                    assignment_counts = self._expert_assignment_counts(
                        log_expert_assign,
                        self.num_experts,
                    )
                elif assignment_counts is not None:
                    assignment_counts = np.asarray(jax.device_get(assignment_counts))
            else:
                if needs_raw_expert_assign:
                    distill_policy_state, loss, aux_info, (expert_assign, expert_weight) = distill_update_step_unmasked_logged(
                        distill_policy_state,
                        batch,
                    )
                    assignment_counts = None
                else:
                    distill_policy_state, loss, aux_info, assignment_counts = distill_update_step_unmasked(
                        distill_policy_state,
                        batch,
                    )
                    expert_assign = None
                    expert_weight = None
                loss = jax.block_until_ready(loss)
                if needs_raw_expert_assign:
                    log_expert_assign = expert_assign
                    log_expert_weight = expert_weight
                    assignment_counts = self._expert_assignment_counts(
                        log_expert_assign,
                        self.num_experts,
                    )
                elif assignment_counts is not None:
                    assignment_counts = np.asarray(jax.device_get(assignment_counts))
            update_time_accum += time.time() - update_start_time

            if assignment_counts is not None:
                if stage_assignment_counts is None:
                    stage_assignment_counts = np.array(
                        assignment_counts,
                        dtype=np.float64,
                        copy=True,
                    )
                else:
                    stage_assignment_counts += assignment_counts

            if self.moe_vis and log_expert_assign is not None:
                self.log_expert_usage(
                    expert_assign,
                    expert_weight,
                    self.stats['step'],
                    wandb_enabled,
                )

            self.stats['step'] += 1
            self.stats['round_step'] += 1
            self.stats['dropout_key'] = new_dropout_key
            update_steps_done += 1
            log_window_updates += 1
            recent_losses.append(loss)

            should_log = (
                epoch_finished
                if epoch_ordered_batches
                else self.stats['step'] % max(1, log_frequency) == 0
            )
            if should_log:
                elapsed = time.time() - train_start_time
                sps = update_steps_done / max(elapsed, 1e-6)
                interval_sample_time = sample_time_accum
                interval_transfer_time = transfer_time_accum
                interval_update_time = update_time_accum
                interval_valid_samples = max(1, valid_samples_accum)
                epoch_seconds = time.time() - epoch_start_time
                mean_recent_loss = float(jax.device_get(jnp.mean(jnp.asarray(recent_losses))))
                recent_losses = []
                sample_time_accum = 0.0
                transfer_time_accum = 0.0
                update_time_accum = 0.0
                valid_samples_accum = 0
                log_window_updates = 0
                loss_logs = {
                    k: v for k, v in aux_info.items() if k.startswith("losses/")
                }
                loss_logs["losses/mean_recent_loss"] = mean_recent_loss
                loss_logs["charts/SPS"] = sps
                loss_logs["time/sample_seconds"] = interval_sample_time
                loss_logs["time/transfer_seconds"] = interval_transfer_time
                loss_logs["time/update_seconds"] = interval_update_time
                loss_logs["time/sample_seconds_per_item"] = (
                    interval_sample_time / interval_valid_samples
                )
                loss_logs["time/transfer_seconds_per_item"] = (
                    interval_transfer_time / interval_valid_samples
                )
                loss_logs["time/update_seconds_per_item"] = (
                    interval_update_time / interval_valid_samples
                )
                if epoch_ordered_batches:
                    loss_logs["time/epoch_seconds"] = epoch_seconds
                    loss_logs["charts/current_epoch"] = epoch_index + 1
                loss_logs["charts/global_batch_size"] = global_batch_size
                loss_logs["charts/num_update_devices"] = num_update_devices
                logs["distill/loss"].append(mean_recent_loss)
                self.log_expert_assignment_heatmaps(
                    log_expert_assign,
                    log_batch_task_ids,
                    step=self.stats["step"],
                    wandb_enabled=wandb_enabled,
                    prefix="experts/train_assignment",
                )
                regularizer_suffix = ""
                regularizer_loss = loss_logs.get(
                    "losses/continual_regularization_loss"
                )
                regularizer_ratio = loss_logs.get(
                    "losses/continual_regularization_to_distill_ratio"
                )
                if regularizer_loss is not None and regularizer_ratio is not None:
                    regularizer_loss_float = float(jax.device_get(regularizer_loss))
                    regularizer_ratio_float = float(jax.device_get(regularizer_ratio))
                    regularizer_suffix = (
                        f", regularizer={regularizer_loss_float:.6f}, "
                        f"regularizer/distill={regularizer_ratio_float:.6f}"
                    )
                print(
                    f"[CPD train] update_step={update_steps_done}/{total_update_steps}, "
                    f"global_step={self.stats['step']}, loss={mean_recent_loss:.6f}, "
                    f"updates/s={sps:.2f}, sample={interval_sample_time:.3f}s, "
                    f"transfer={interval_transfer_time:.3f}s, update={interval_update_time:.3f}s"
                    f"{regularizer_suffix}"
                    + (
                        f", epoch={epoch_index + 1}/{distill_num_epochs}, "
                        f"epoch_time={epoch_seconds:.3f}s"
                        if epoch_ordered_batches
                        else ""
                    )
                )
                if wandb_enabled:
                    wandb.log(loss_logs, step=self.stats['step'])
                if epoch_ordered_batches:
                    epoch_start_time = time.time()
                mse_loss = aux_info.get("losses/distill_mse_loss")
                if (
                    mse_loss is not None
                    and plateau_threshold > 0
                    and not plateau_applied
                ):
                    mse_loss_float = float(jax.device_get(mse_loss))
                    if last_logged_mse_loss is not None:
                        mse_delta = abs(last_logged_mse_loss - mse_loss_float)
                        if mse_delta < plateau_threshold:
                            plateau_count += 1
                        else:
                            plateau_count = 0
                        if plateau_count >= max(1, plateau_patience):
                            print(
                                "\033[1;33m[CPD train] Loss plateau reached; "
                                "freezing gates and reducing expert/shared LR scale.\033[0m"
                            )
                            param_mask = self._build_freeze_mask(
                                params=state_for_eval().params,
                                freeze_type="plateau",
                                scale=plateau_scale,
                            )
                            param_mask_for_update = _match_mask_to_params(
                                param_mask,
                                state_for_eval().params,
                            )
                            if use_parallel_update:
                                parallel_param_mask = (
                                    jax.device_put_replicated(
                                        param_mask_for_update,
                                        update_devices,
                                    )
                                    if param_mask_for_update is not None
                                    else None
                                )
                            plateau_applied = True
                    last_logged_mse_loss = mse_loss_float

            should_save_checkpoint = (
                checkpoint_fn is not None
                and save_frequency > 0
                and (
                    (
                        epoch_ordered_batches
                        and epoch_finished
                        and (epoch_index + 1) % save_frequency == 0
                    )
                    or (
                        not epoch_ordered_batches
                        and update_steps_done % save_frequency == 0
                    )
                )
            )
            if should_save_checkpoint:
                checkpoint_progress = (
                    epoch_index + 1 if epoch_ordered_batches else update_steps_done
                )
                run_checkpoint(state_for_eval(), param_mask, checkpoint_progress)
            should_evaluate = (
                eval_fn is not None
                and eval_frequency > 0
                and epoch_finished
                and (
                    (
                        epoch_ordered_batches
                        and (epoch_index + 1) % eval_frequency == 0
                    )
                    or (
                        not epoch_ordered_batches
                        and update_steps_done % eval_frequency == 0
                    )
                )
            )
            if should_evaluate:
                evaluation_progress = (
                    epoch_index + 1 if epoch_ordered_batches else update_steps_done
                )
                run_evaluation(state_for_eval(), param_mask, evaluation_progress)

            for k, v in aux_info.items():
                logs[k].append(v)

        if recent_losses:
            logs["distill/loss"].append(
                float(jax.device_get(jnp.mean(jnp.asarray(recent_losses))))
            )


        final_policy_state = state_for_eval()
        updated_self = self.replace(
            policy=self.policy.replace(params=final_policy_state.params),
            key=key,
            _param_mask=param_mask,
        )
        if stage_assignment_counts is not None:
            total_counts = stage_assignment_counts.sum(axis=0)
            usage = total_counts / max(float(np.sum(total_counts)), 1.0)
            block_totals = np.maximum(
                stage_assignment_counts.sum(axis=1, keepdims=True),
                1.0,
            )
            block_usage = stage_assignment_counts / block_totals
            stats = dict(updated_self.stats)
            stats["router_stage_assignment_counts"] = stage_assignment_counts
            stats["router_stage_usage"] = usage.astype(np.float32)
            stats["router_stage_block_usage"] = block_usage.astype(np.float32)
            updated_self = updated_self.replace(stats=stats)
        final_checkpoint_progress = (
            distill_num_epochs if epoch_ordered_batches else update_steps_done
        )
        run_checkpoint(final_policy_state, param_mask, final_checkpoint_progress)
        if eval_fn is not None and eval_frequency > 0:
            final_evaluation_progress = (
                distill_num_epochs if epoch_ordered_batches else update_steps_done
            )
            if not (
                epoch_ordered_batches
                and final_evaluation_progress % eval_frequency == 0
            ):
                run_evaluation(
                    final_policy_state,
                    param_mask,
                    final_evaluation_progress,
                )

        # 8. 准备最终的日志
        final_logs = {"distill/loss": logs["distill/loss"][-1] if logs["distill/loss"] else 0.0}
        # print(final_logs)
        print(f"[CPD train] Finished {update_steps_done} update steps.", final_logs)
        return updated_self, final_logs

    def Sequpdate(self, *args, **kwargs) -> tuple[Self, LogDict]:
        """Backward-compatible alias for older experiment scripts."""
        return self.update(*args, **kwargs)


    @staticmethod
    def _expert_assignment_counts(
        expert_ids: Array | None,
        num_experts: int,
    ) -> np.ndarray | None:
        if expert_ids is None:
            return None
        ids = np.asarray(jax.device_get(expert_ids))
        if ids.size == 0 or ids.ndim < 4:
            return None
        if ids.ndim == 5:
            num_blocks = ids.shape[1]
            ids = np.transpose(ids, (1, 0, 2, 3, 4)).reshape(
                num_blocks,
                ids.shape[0] * ids.shape[2],
                ids.shape[3],
                ids.shape[4],
            )
        elif ids.ndim != 4:
            return None

        counts = np.zeros((ids.shape[0], int(num_experts)), dtype=np.float64)
        for block_idx in range(ids.shape[0]):
            block_ids = ids[block_idx].reshape(-1).astype(np.int32)
            block_ids = block_ids[
                (block_ids >= 0)
                & (block_ids < int(num_experts))
            ]
            if block_ids.size == 0:
                continue
            counts[block_idx] = np.bincount(
                block_ids,
                minlength=int(num_experts),
            )[: int(num_experts)]
        return counts

    def boost_router_targets(
        self,
        target_experts: list[int] | tuple[int, ...],
        boost: float = 1.0,
    ) -> "CPD":
        """Add a temporary prior to router bias columns for selected experts."""
        target_experts = sorted(
            {
                int(expert)
                for expert in target_experts
                if 0 <= int(expert) < int(self.num_experts)
            }
        )
        if not target_experts:
            return self

        params_un = unfreeze(self.policy.params)
        params_flat = flatten_dict(params_un)
        updated_flat = {}
        changed = 0
        target_array = jnp.asarray(target_experts, dtype=jnp.int32)
        for key, leaf in params_flat.items():
            key_text = "/".join(str(part).lower() for part in key)
            is_gate_bias = (
                ("moe" in key_text and "gate" in key_text)
                or ("br_moe" in key_text and "expert_routers" in key_text)
            ) and "bias" in key_text
            if is_gate_bias and leaf.ndim >= 1 and leaf.shape[-1] >= self.num_experts:
                boost_values = jnp.zeros_like(leaf)
                boost_values = boost_values.at[..., target_array].add(float(boost))
                updated_flat[key] = leaf + boost_values
                changed += 1
            else:
                updated_flat[key] = leaf

        if changed == 0:
            print(
                f"\033[33m[Router Boost] No router bias matched for targets "
                f"{target_experts}; model unchanged.\033[0m"
            )
            return self

        stats = dict(self.stats)
        stats["router_last_boost_targets"] = np.asarray(target_experts, dtype=np.int32)
        stats["router_last_boost"] = float(boost)
        print(
            f"\033[1;33m[Router Boost] Added bias boost={float(boost):.3f} "
            f"to expert(s) {target_experts} across {changed} router bias leaf/leaves.\033[0m"
        )
        return self.replace(
            policy=self.policy.replace(params=freeze(unflatten_dict(updated_flat))),
            stats=stats,
        )


    @staticmethod
    def _build_orthogonal_projection_mask(
        params: FrozenDict,
        scope: Literal["moe", "gate", "all"],
    ) -> FrozenDict:
        params_is_frozen = isinstance(params, FrozenDict)
        params_un = unfreeze(params) if params_is_frozen else params
        params_flat = flatten_dict(params_un)

        def matches(path: tuple) -> bool:
            key = "/".join(str(part).lower() for part in path)
            if scope == "all":
                return True
            if scope == "gate":
                return "gate" in key or "router" in key
            return (
                "moe" in key
                or "expert" in key
                or "gate" in key
                or "router" in key
            )

        mask_flat = {
            key: jnp.ones_like(value, dtype=jnp.float32)
            if matches(key)
            else jnp.zeros_like(value, dtype=jnp.float32)
            for key, value in params_flat.items()
        }
        mask = unflatten_dict(mask_flat)
        return freeze(mask) if params_is_frozen else mask


    def log_expert_assignment_heatmaps(
        self,
        expert_ids: Array | None,
        task_ids: Array | None,
        step: int,
        wandb_enabled: bool,
        prefix: str = "experts/train_assignment",
    ) -> None:
        """Log per-block expert assignment ratios as task-by-expert heatmaps."""
        if not wandb_enabled or expert_ids is None:
            return

        ids = np.asarray(jax.device_get(expert_ids))
        if ids.size == 0 or ids.ndim < 4:
            return

        # Non-pmap: [block, batch, seq, topk].
        # Pmap: [device, block, per_device_batch, seq, topk].
        if ids.ndim == 5:
            num_blocks = ids.shape[1]
            ids = np.transpose(ids, (1, 0, 2, 3, 4)).reshape(
                num_blocks,
                ids.shape[0] * ids.shape[2],
                ids.shape[3],
                ids.shape[4],
            )
        elif ids.ndim != 4:
            return

        batch_size = ids.shape[1]
        if task_ids is None:
            task_array = np.zeros((batch_size,), dtype=np.int32)
            task_labels = ["all"]
        else:
            task_array = np.asarray(jax.device_get(task_ids)).reshape(-1).astype(np.int32)
            if task_array.size < batch_size:
                repeat = int(np.ceil(batch_size / max(1, task_array.size)))
                task_array = np.repeat(task_array, repeat)
            task_array = task_array[:batch_size]
            task_labels = None

        if task_array.size != batch_size:
            return

        valid_ids = ids[np.isfinite(ids)]
        if valid_ids.size == 0:
            return
        max_expert = max(
            int(self.num_experts),
            int(np.max(valid_ids)) + 1,
        )
        unique_tasks = np.unique(task_array)
        if task_labels is None:
            task_labels = [str(int(task_id)) for task_id in unique_tasks]

        log_data = {}
        for block_idx in range(ids.shape[0]):
            heatmap = np.zeros((len(unique_tasks), max_expert), dtype=np.float32)
            block_ids = ids[block_idx].astype(np.int32)
            for row_idx, task_id in enumerate(unique_tasks):
                task_mask = task_array == task_id
                if not np.any(task_mask):
                    continue
                selected = block_ids[task_mask].reshape(-1)
                selected = selected[(selected >= 0) & (selected < max_expert)]
                if selected.size == 0:
                    continue
                counts = np.bincount(selected, minlength=max_expert).astype(np.float32)
                heatmap[row_idx] = counts / max(float(np.sum(counts)), 1.0)

            fig_height = max(3.0, 0.28 * len(unique_tasks) + 1.8)
            fig_width = max(6.0, 0.32 * max_expert + 2.5)
            fig, ax = plt.subplots(figsize=(fig_width, fig_height))
            image = ax.imshow(heatmap, aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
            ax.set_title(f"Expert assignment block {block_idx}")
            ax.set_xlabel("Expert")
            ax.set_ylabel("Task")
            ax.set_xticks(np.arange(max_expert))
            ax.set_xticklabels([str(idx) for idx in range(max_expert)], rotation=90)
            ax.set_yticks(np.arange(len(unique_tasks)))
            ax.set_yticklabels(task_labels)
            ax.tick_params(axis="both", labelsize=7)
            fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02, label="assignment ratio")
            fig.tight_layout()
            log_data[f"{prefix}/block_{block_idx}"] = wandb.Image(fig)
            plt.close(fig)

        if log_data:
            wandb.log(log_data, step=step)


    def log_expert_usage(
        self,
        expert_ids: Array,
        expert_weights: Array,
        step: int,
        wandb_enabled: bool,
    ) -> None:
        """Log top-k assignment counts and weights for dead-expert diagnosis."""
        if not wandb_enabled or step % 100 != 0:
            return

        ids = np.asarray(jax.device_get(expert_ids))
        # weights = np.asarray(jax.device_get(expert_weights))
        log_data = {}
        for layer_idx in range(ids.shape[0]):
            counts = np.bincount(
                ids[layer_idx].reshape(-1).astype(np.int32),
                minlength=self.num_experts,
            )
            # weighted = np.bincount(
            #     ids[layer_idx].reshape(-1).astype(np.int32),
            #     weights=weights[layer_idx].reshape(-1),
            #     minlength=self.num_experts,
            # )
            for expert_idx in range(self.num_experts):
                prefix = f"experts/layer_{layer_idx}/expert_{expert_idx}"
                log_data[f"{prefix}/assignment_count"] = int(counts[expert_idx])
                # log_data[f"{prefix}/assignment_weight"] = float(weighted[expert_idx])
            log_data[f"experts/layer_{layer_idx}/dead_count"] = int(np.sum(counts == 0))
        wandb.log(log_data, step=step)

    def expand_experts(self, num_experts_to_add: int) -> "CPD":
        """
        动态扩展 SeqTransformerPolicy 的专家数量，并迁移旧参数。
        返回一个新的 CPD 实例。
        """
        config = self.CPD_config_copy
        env_config = self.env_config_copy

        if self.policy_kind not in ("SeqTransformerPolicy", "BRMoEPolicy"):
            print(
                f"\033[31m[CPD Expand] Skipped. Policy is {self.policy_kind}, "
                "expected SeqTransformerPolicy or BRMoEPolicy.\033[0m"
            )
            return self
        if num_experts_to_add <= 0:
            print("\033[33m[CPD Expand] No experts requested; keeping the current model unchanged.\033[0m")
            return self.replace(_param_mask=None)

        print(f"\033[33m[CPD Expand] Expanding experts by {num_experts_to_add} per layer...\033[0m")

        new_key, init_key = jax.random.split(self.key)

        # 重构 Dummy Observation
        dummy_obs = jnp.array(
            [env_config.observation_space.sample() for _ in range(self.num_tasks)]
        )
        if self.use_te:
            dummy_obs = jnp.concatenate([dummy_obs, jnp.zeros((self.num_tasks, config.te_len))], axis=-1)
        if self.use_task_one_hot:
            dummy_obs = jnp.concatenate(
                [dummy_obs, jnp.zeros((self.num_tasks, config.task_one_hot_dim))],
                axis=-1,
            )

        new_config = copy.deepcopy(config)
        old_num_experts = self.num_experts
        new_total_experts = old_num_experts + num_experts_to_add

        new_network_config = dataclasses.replace(
            config.policy_config.network_config,
            num_experts=new_total_experts
        )
        
        new_policy_config = dataclasses.replace(
            config.policy_config,
            network_config=new_network_config
        )
        
        new_config = dataclasses.replace(
            config,
            policy_config=new_policy_config
        )

        policy_cls = (
            BRMoEPolicy
            if self.policy_kind == "BRMoEPolicy"
            else SeqTransformerPolicy
        )
        new_policy_net = policy_cls(
            action_dim=env_config.action_space.shape[0],
            config=new_config.policy_config,
            hidden_dim=new_config.hidden_size,
            seq_len=CPD_SEQ_LEN,
        )
        # 获取新参数形状 (包含新专家的随机初始化)
        new_params = new_policy_net.init(init_key, dummy_obs)
        
        # 6. 参数copy
        new_params_flat = flatten_dict(unfreeze(new_params))
        old_params_flat = flatten_dict(unfreeze(self.policy.params))
        merged_params_flat = {}
        mask_flat = {}
        rng = self.key
        rng, source_rng = jax.random.split(rng)
        source_indices = jax.random.randint(
            source_rng,
            (num_experts_to_add,),
            minval=0,
            maxval=old_num_experts,
        )
        
        for key, new_val in new_params_flat.items():
            # 默认设为 1.0 (全训练)
            mask_flat[key] = jnp.ones_like(new_val, dtype=jnp.float32)
            
            if key in old_params_flat:
                old_val = old_params_flat[key]
                
                # === Case A: Gate (路由) ===
                is_switch_gate = 'moe' in key and 'gate' in key and 'fc' in key
                is_br_router = 'br_moe' in key and 'expert_routers' in key
                is_expert_bank = (
                    ('moe' in key and 'experts' in key)
                    or (
                        'br_moe' in key
                        and 'experts' in key
                        and 'shared_expert' not in key
                    )
                )

                if is_switch_gate or is_br_router:
                    if 'kernel' in key: 
                        # shape: (hidden, new_total_experts)
                        # 1. 恢复旧权重
                        merged_val = new_val.at[..., :old_num_experts].set(old_val)
                        rng, noise_rng = jax.random.split(rng)
                        copied_columns = jnp.take(old_val, source_indices, axis=-1)
                        copied_columns += (
                            jax.random.normal(noise_rng, copied_columns.shape) * 1e-4
                        )
                        merged_val = merged_val.at[..., old_num_experts:].set(copied_columns)
                        
                        # 2. 构建掩码 (0.0 = Freeze, 1.0 = Train)
                        # 冻结指向旧专家的路由权重 (前 old_num_experts 列设为 0)
                        mask_val = jnp.ones_like(merged_val, dtype=jnp.float32) 
                        # mask_val = mask_val.at[:, :old_num_experts].set(0.0)
                        # mask_val = mask_val.at[:, old_num_experts:].set(1.0)
                        mask_flat[key] = mask_val
                        
                    elif 'bias' in key:
                        merged_val = new_val.at[..., :old_num_experts].set(old_val)
                        # Give copied experts a short warm-up advantage. With
                        # hard top-k, a negative bias can leave them with zero
                        # gradient forever.
                        merged_val = merged_val.at[..., old_num_experts:].set(jnp.max(old_val) + 0.1)

                        mask_val = jnp.ones_like(merged_val, dtype=jnp.float32)
                        # mask_val = mask_val.at[:old_num_experts].set(0.0)
                        # mask_val = mask_val.at[old_num_experts:].set(1.0)
                        mask_flat[key] = mask_val
                    else:
                        merged_val = old_val
                        
                    merged_params_flat[key] = merged_val

                # === Case B: Expert (专家) 权重 ===
                elif is_expert_bank:
                    # shape: (new_total_experts, input, output)
                    # 1. 恢复旧专家
                    merged_val = new_val.at[:old_num_experts, ...].set(old_val)
                    
                    # 2. Net2WiderNet 初始化
                    if num_experts_to_add > 0:
                        source_experts = old_val[source_indices]
                        rng, noise_rng = jax.random.split(rng)
                        expert_noise = jax.random.normal(noise_rng, source_experts.shape) * 1e-4
                        
                        merged_val = merged_val.at[old_num_experts:, ...].set(source_experts + expert_noise)
                    
                    merged_params_flat[key] = merged_val
                    
                    mask_val = jnp.zeros_like(merged_val, dtype=jnp.float32)
                    mask_val = mask_val.at[:old_num_experts, ...].set(0.0)
                    mask_val = mask_val.at[old_num_experts:, ...].set(1.0)
                    mask_flat[key] = mask_val
                    
                # === Case C: 共享层 (Embed, Attention, LN) ===
                else:
                    merged_params_flat[key] = old_val
                    # During expansion warm-up, shared layers and heads stay
                    # fixed so learning new tasks cannot immediately corrupt
                    # the old policy.
                    mask_flat[key] = jnp.zeros_like(old_val, dtype=jnp.float32)
                    # if 'fc' in key or 'log_head' in key:
                    #     mask_flat[key] = jnp.ones_like(old_val, dtype=jnp.float32)  # 可训练
                    # else:
                    #     mask_flat[key] = jnp.zeros_like(old_val, dtype=jnp.float32)  # 冻结
            else:
                # 结构变动的新层
                merged_params_flat[key] = new_val
                mask_flat[key] = jnp.zeros_like(new_val, dtype=jnp.float32)

        merged_params = freeze(unflatten_dict(merged_params_flat))
        param_mask = freeze(unflatten_dict(mask_flat)) 


        # --- 4. 自定义元素级掩码变换 (Element-wise Masking) ---
        # 它可以替代 optax.masked，并且支持 Tensor 内部的部分冻结
        
        def element_wise_masking(mask_tree):
            """
            自定义 Optax 变换：将梯度乘以掩码。
            mask 为 0 的位置，梯度变为 0 (冻结)。
            mask 为 1 的位置，梯度保持不变 (训练)。
            """
            def init_fn(params):
                return optax.EmptyState()
            
            def update_fn(updates, state, params=None):
                # jax.tree_map 支持广播，这里我们让 updates 和 mask_tree 结构一致并相乘
                new_updates = jax.tree_map(lambda u, m: u * m, updates, mask_tree)
                return new_updates, state
            
            return optax.GradientTransformation(init_fn, update_fn)

        # 组合优化器: Adam -> Masking
        # 逻辑：Adam 计算出所有参数的梯度 -> Masking 强行把冻结部分的梯度抹为 0
        optimizer_chain = optax.chain(
            optax.adam(learning_rate=new_config.learning_rate),
            element_wise_masking(param_mask)
        )

        optimizer_chain = _maybe_start_trac(
            optimizer_chain,
            new_config.use_trac,
            "CPD expand",
        )

        new_policy_state = TrainState.create(
            apply_fn=new_policy_net.apply,
            params=merged_params,
            tx=optimizer_chain, 
        )


        print(f"\033[32m[CPD Expand] Success! Experts: {old_num_experts} -> {new_total_experts}. Optimizer reset.\033[0m")

        # 8. 返回更新了 policy 和 num_experts 的新实例，并保存 param_mask
        return self.replace(
            policy=new_policy_state,
            num_experts=new_total_experts,
            key=new_key,
            _param_mask=param_mask  # 保存 mask 以便 Sequpdate 使用
        )


    def freeze_params(
        self,
        type: Literal[
            'experts',
            'gating',
            'permanent',
            'expand',
            'plateau',
            'gate_only',
            'router_rebalance',
            'unfreeze',
        ],
        old_num_experts: int | None = None,
        freeze_all_gate: bool = False,
    ) -> "CPD":
        params = self.policy.params
        if type == 'unfreeze':
            param_mask = None
        elif type in {'experts', 'gating', 'permanent', 'expand'}:
            assert old_num_experts is not None, (
                f"old_num_experts must be provided when freeze type is {type}"
            )
            param_mask = self._build_freeze_mask(
                params=params,
                freeze_type=type,
                old_num_experts=old_num_experts,
                freeze_all_gate=freeze_all_gate,
            )
        elif type in {'plateau', 'gate_only', 'router_rebalance'}:
            param_mask = self._build_freeze_mask(
                params=params,
                freeze_type=type,
            )
        else:
            raise ValueError(f"Unknown freeze type: {type}")
        return self.replace(_param_mask=param_mask)

    @staticmethod
    def _is_gate_param(key: tuple) -> bool:
        return ("moe" in key and "gate" in key) or (
            "br_moe" in key and "expert_routers" in key
        )

    @staticmethod
    def _is_moe_param(key: tuple) -> bool:
        return "moe" in key or "br_moe" in key

    @staticmethod
    def _is_expert_bank_param(key: tuple) -> bool:
        return ("moe" in key and "experts" in key) or (
            "br_moe" in key
            and "experts" in key
            and "shared_expert" not in key
        )

    @staticmethod
    def _build_param_mask(params: FrozenDict, mask_fn) -> FrozenDict:
        params_un = unfreeze(params) if isinstance(params, FrozenDict) else params
        params_flat = flatten_dict(params_un)
        mask_flat = {
            key: jnp.asarray(mask_fn(key, leaf), dtype=jnp.float32)
            for key, leaf in params_flat.items()
        }
        return freeze(unflatten_dict(mask_flat))

    def _build_freeze_mask(
        self,
        params: FrozenDict,
        freeze_type: str,
        old_num_experts: int | None = None,
        freeze_all_gate: bool = False,
        scale: float = 0.1,
        shared_scale: float = 0.1,
    ) -> FrozenDict:
        old_count = (
            max(0, min(int(old_num_experts), self.num_experts))
            if old_num_experts is not None
            else 0
        )

        def mask_fn(key, leaf):
            mask_val = jnp.ones_like(leaf, dtype=jnp.float32)
            is_gate = self._is_gate_param(key)
            is_moe = self._is_moe_param(key)
            is_expert_bank = self._is_expert_bank_param(key)

            if freeze_type == "expand":
                if is_gate and old_count > 0:
                    mask_val = mask_val.at[..., :old_count].set(0.0)
                elif not is_moe:
                    mask_val = jnp.full_like(leaf, shared_scale, dtype=jnp.float32)
            elif freeze_type == "plateau":
                mask_val = (
                    jnp.zeros_like(leaf, dtype=jnp.float32)
                    if is_gate
                    else jnp.full_like(leaf, scale, dtype=jnp.float32)
                )
            elif freeze_type in {"gate_only", "gating"}:
                if is_gate:
                    mask_val = jnp.zeros_like(leaf, dtype=jnp.float32)
            elif freeze_type == "router_rebalance":
                if not is_moe:
                    mask_val = jnp.full_like(leaf, shared_scale, dtype=jnp.float32)
            elif freeze_type == "permanent":
                if is_expert_bank and old_count > 0:
                    mask_val = mask_val.at[:old_count, ...].set(0.0)
                elif is_gate:
                    if freeze_all_gate:
                        mask_val = jnp.zeros_like(leaf, dtype=jnp.float32)
                    elif old_count > 0:
                        mask_val = mask_val.at[..., :old_count].set(0.0)
            elif freeze_type == "experts":
                mask_val = jnp.zeros_like(leaf, dtype=jnp.float32)
                if is_expert_bank:
                    mask_val = mask_val.at[old_count:, ...].set(1.0)
                elif is_gate:
                    mask_val = mask_val.at[..., old_count:].set(1.0)
            else:
                raise ValueError(f"Unknown freeze mask type: {freeze_type}")
            return mask_val

        return self._build_param_mask(params, mask_fn)

    def compute_expert_usage_from_dataset(
        self,
        dataset: dict[str, Array],
        batch_size: int = 128,
    ) -> dict:
        """
        统计 dataset（含字段 'observations' 和 'task_id'）上每层每个专家按任务的使用权重。
        返回 usage_probs: dict 包含:
            - 'usage_counts': np.array(shape=(num_layers, num_experts, num_tasks)) 累计权重
            - 'usage_probs':  normalized version over experts per (layer,task)
            - 'num_layers', 'num_experts', 'num_tasks', 'seq_len'
        要求模型 aux_info 中包含 'expert_assignments' 与 'expert_weights'（Sequpdate 已有）。
        """
        import math
        # 抽取必要信息
        raw_observations = np.asarray(dataset['observations'])
        observations = raw_observations.reshape((-1, raw_observations.shape[-1]))
        task_ids = np.asarray(dataset.get('task_id')).reshape(-1)
        if task_ids.size != observations.shape[0] and task_ids.size > 0:
            repeat = max(1, observations.shape[0] // task_ids.size)
            task_ids = np.repeat(task_ids, repeat)[:observations.shape[0]]
        N = observations.shape[0]
        # 先用一个小 batch 获取 num_layers/num_experts
        sample_obs = jnp.asarray(observations[:min(batch_size, N)])
        # 调用 apply_fn 获取 aux_info
        _, aux = self.policy.apply_fn(self.policy.params, sample_obs, deterministic=True)
        if aux is None or 'expert_assignments' not in aux or 'expert_weights' not in aux:
            raise RuntimeError("模型 apply_fn 未返回 expert_assignments/expert_weights，请确保 network_config.use_aux_loss=True 并返回 aux 信息。")
        expert_assign = aux['expert_assignments']  # jax arrays
        expert_weight = aux['expert_weights']
        # shapes: (num_layers, batch, seq_len, topk) and same for weight
        num_layers = int(expert_assign.shape[0])
        topk = int(expert_assign.shape[-1])
        # 推断 num_experts：取expert_assign最大值+1
        max_idx = int(jnp.max(expert_assign))
        num_experts = max_idx + 1
        # 推断 num_tasks：以 task_id 最大值为准（+1）
        num_tasks = int(task_ids.max()) + 1

        # seq_len from assign shape
        seq_len = int(expert_assign.shape[2])

        # 初始化计数器
        usage_counts = np.zeros((num_layers, num_experts, num_tasks), dtype=np.float64)

        # 按 batch 处理全部数据（为了稳妥，使用 numpy 循环）
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            batch_obs = observations[start:end]
            batch_obs_in = jnp.asarray(batch_obs)

            _, aux = self.policy.apply_fn(self.policy.params, batch_obs_in, deterministic=True)
            expert_assign_b = np.array(aux['expert_assignments'])  # (L, B, S, K)
            expert_weight_b = np.array(aux['expert_weights'])      # (L, B, S, K)
            bsize = expert_assign_b.shape[1]
            for b in range(bsize):
                global_idx = start + b
                tid = int(task_ids[global_idx])
                for l in range(num_layers):
                    for s in range(expert_assign_b.shape[2]):
                        for k in range(expert_assign_b.shape[3]):
                            idx = int(expert_assign_b[l, b, s, k])
                            w = float(expert_weight_b[l, b, s, k])
                            usage_counts[l, idx, tid] += w

        # 归一化为概率：对每个 (layer, task) 在 experts 上归一
        usage_probs = np.zeros_like(usage_counts)
        for l in range(num_layers):
            for t in range(num_tasks):
                tot = usage_counts[l, :, t].sum()
                if tot > 0:
                    usage_probs[l, :, t] = usage_counts[l, :, t] / tot
                else:
                    # 若 task 在数据中未出现或未采到，则均匀分配（避免 0/0）
                    usage_probs[l, :, t] = np.ones((num_experts,)) / num_experts

        return {
            'usage_counts': usage_counts,
            'usage_probs': usage_probs,
            'num_layers': num_layers,
            'num_experts': num_experts,
            'num_tasks': num_tasks,
            'seq_len': seq_len,
        }


    def build_gating_targets_from_usage(self, dataset: dict[str, Array], usage_info: dict) -> Array:
        """
        将 usage_info 中按 task 的专家概率广播回 dataset 的每个样本，形成 gating_targets，
        供 Sequpdate 使用。返回 gating_targets 形状为 (N, num_layers, seq_len, num_experts)
        其中 N = dataset['observations'].shape[0]。
        """
        observations = dataset['observations']
        task_ids = np.array(dataset.get('task_id'))
        N = observations.shape[0]
        num_layers = usage_info['num_layers']
        num_experts = usage_info['num_experts']
        seq_len = usage_info['seq_len']

        gating_targets = np.zeros((N, num_layers, seq_len, num_experts), dtype=np.float32)
        for i in range(N):
            t = int(task_ids[i])
            for l in range(num_layers):
                # usage probs shape (num_experts,)
                probs = usage_info['usage_probs'][l, :, t]  # (num_experts,)
                # broadcast to seq_len
                gating_targets[i, l, :, :] = np.broadcast_to(probs[None, :], (seq_len, num_experts))

        return jnp.asarray(gating_targets)
