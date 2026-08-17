"""CKA-style continual policy distillation.

This variant keeps the original CPD evaluation/data interface. After the first
stage, the policy action heads (``self.fc`` and ``self.log_head``) are
represented with CKA knowledge vectors while the shared policy backbone remains
frozen at the stage-1 base. The effective policy parameters are:

    frozen_base with heads = base_heads + sum_j softmax(beta)_j * pool_j + current_vector
"""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Literal
from typing_extensions import Self
from typing_extensions import override
import time

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb
from flax.core import FrozenDict, freeze, unfreeze
from flax.training.train_state import TrainState
from jaxtyping import Array

from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.config.rl import OffPolicyTrainingConfig
from metaworld_algorithms.types import LogDict

from .cpd import CPD, CPDConfig


@dataclass(frozen=True)
class CKACPDConfig(CPDConfig):
    """CPD with CKA-style action-head knowledge-vector adaptation."""

    cka_learning_rate: float | None = None
    cka_alpha_learning_rate: float | None = None
    cka_max_pool_size: int = 40
    cka_delta_theta_mode: Literal["T", "TAT"] = "T"


_CKA_STATE_KEY = "__cka_state__"
_CKA_HEAD_NAMES = ("fc", "log_head")


def _tree_zeros_like(tree):
    return jax.tree_util.tree_map(jnp.zeros_like, tree)


def _to_plain_dict(tree):
    if isinstance(tree, FrozenDict):
        tree = unfreeze(tree)
    if isinstance(tree, Mapping):
        return {key: _to_plain_dict(value) for key, value in tree.items()}
    return tree


def _to_frozen_dict(tree) -> FrozenDict:
    return freeze(_to_plain_dict(tree))


def _split_embedded_cka_state(params: FrozenDict) -> tuple[FrozenDict, dict | None]:
    params = _to_plain_dict(params)
    state = params.pop(_CKA_STATE_KEY, None)
    return _to_frozen_dict(params), state


def _strip_embedded_cka_state(params: FrozenDict) -> FrozenDict:
    params, _ = _split_embedded_cka_state(params)
    return params


def _attach_embedded_cka_state(params: FrozenDict, state: dict) -> FrozenDict:
    params = _to_plain_dict(_strip_embedded_cka_state(params))
    params[_CKA_STATE_KEY] = _to_plain_dict(state)
    return _to_frozen_dict(params)


def _has_wrapped_params(params: Mapping) -> bool:
    return "params" in params and isinstance(params["params"], Mapping)


def _get_policy_heads(params: FrozenDict) -> FrozenDict:
    params = _to_plain_dict(_strip_embedded_cka_state(params))
    if _has_wrapped_params(params):
        policy_params = params["params"]
        missing = [name for name in _CKA_HEAD_NAMES if name not in policy_params]
        if not missing:
            return _to_frozen_dict(
                {name: policy_params[name] for name in _CKA_HEAD_NAMES}
            )
    raise KeyError(
        "CKA-CPD expected policy params to contain "
        f"{', '.join(f'params/{name}' for name in _CKA_HEAD_NAMES)}."
    )


def _as_head_vector(
    vector: FrozenDict,
    base_params: FrozenDict | None = None,
) -> FrozenDict:
    vector = _to_plain_dict(vector)
    if _has_wrapped_params(vector) and "fc" in vector["params"]:
        vector = vector["params"]
    if any(name in vector for name in _CKA_HEAD_NAMES):
        heads = {}
        for name in _CKA_HEAD_NAMES:
            if name in vector:
                heads[name] = vector[name]
            elif base_params is not None:
                heads[name] = _tree_zeros_like(_get_policy_heads(base_params)[name])
            else:
                raise KeyError(
                    f"CKA head vector is missing '{name}' and no base params "
                    "were provided to infer a zero vector."
                )
        return _to_frozen_dict(heads)
    if base_params is not None:
        # Legacy checkpoints stored only the fc subtree. Keep them readable by
        # treating the missing log_head vector as zero.
        heads = _to_plain_dict(_tree_zeros_like(_get_policy_heads(base_params)))
        heads["fc"] = vector
        return _to_frozen_dict(heads)
    raise KeyError(
        "CKA head vector must contain 'fc' and 'log_head' entries."
    )


def _replace_policy_heads(params: FrozenDict, head_params: FrozenDict) -> FrozenDict:
    params = _to_plain_dict(_strip_embedded_cka_state(params))
    head_params = _to_plain_dict(_as_head_vector(head_params, _to_frozen_dict(params)))
    if _has_wrapped_params(params):
        missing = [name for name in _CKA_HEAD_NAMES if name not in params["params"]]
        if missing:
            raise KeyError(
                "CKA-CPD expected policy params to contain "
                f"{', '.join(f'params/{name}' for name in _CKA_HEAD_NAMES)}."
            )
        for name in _CKA_HEAD_NAMES:
            params["params"][name] = head_params[name]
    else:
        raise KeyError(
            "CKA-CPD expected wrapped policy params with a top-level 'params' key."
        )
    return _to_frozen_dict(params)


def _head_delta(params: FrozenDict, base_params: FrozenDict) -> FrozenDict:
    return _to_frozen_dict(
        jax.tree_util.tree_map(
            lambda p, b: jnp.asarray(p) - jnp.asarray(b),
            _to_plain_dict(_get_policy_heads(params)),
            _to_plain_dict(_get_policy_heads(base_params)),
        )
    )


def _compose_params(
    base_params: FrozenDict,
    pool_vectors: tuple[FrozenDict, ...],
    beta: Array,
    current_vector: FrozenDict,
    template_params: FrozenDict | None = None,
) -> FrozenDict:
    base_heads = _get_policy_heads(base_params)
    current_vector = _to_plain_dict(_as_head_vector(current_vector, base_params))
    pool_vectors = tuple(
        _to_plain_dict(_as_head_vector(vector, base_params))
        for vector in pool_vectors
    )

    if pool_vectors:
        alpha = jax.nn.softmax(beta)

        def weighted_leaf(*leaves):
            stacked = jnp.stack(leaves, axis=0)
            return jnp.tensordot(alpha, stacked, axes=1)

        historical_vector = jax.tree_util.tree_map(weighted_leaf, *pool_vectors)
    else:
        historical_vector = _tree_zeros_like(base_heads)

    head_params = jax.tree_util.tree_map(
        lambda b, hist, cur: b + hist + cur,
        _to_plain_dict(base_heads),
        _to_plain_dict(historical_vector),
        current_vector,
    )
    del template_params
    # CKA protects the action-head decomposition and keeps the stage-1 shared
    # backbone fixed, matching CKA-RL's head-fusion setting.
    return _replace_policy_heads(base_params, head_params)


def _weighted_pool_vector(
    base_params: FrozenDict,
    pool_vectors: tuple[FrozenDict, ...],
    beta: Array,
) -> FrozenDict:
    base_heads = _get_policy_heads(base_params)
    pool_vectors = tuple(
        _to_plain_dict(_as_head_vector(vector, base_params))
        for vector in pool_vectors
    )
    if not pool_vectors:
        return _tree_zeros_like(base_heads)

    alpha = jax.nn.softmax(beta)

    def weighted_leaf(*leaves):
        stacked = jnp.stack(leaves, axis=0)
        return jnp.tensordot(alpha, stacked, axes=1)

    return _to_frozen_dict(jax.tree_util.tree_map(weighted_leaf, *pool_vectors))


def _vector_cosine(a: FrozenDict, b: FrozenDict) -> float:
    a_leaves = [np.ravel(np.asarray(x)) for x in jax.tree_util.tree_leaves(a)]
    b_leaves = [np.ravel(np.asarray(x)) for x in jax.tree_util.tree_leaves(b)]
    if not a_leaves or not b_leaves:
        return 0.0
    avec = np.concatenate(a_leaves)
    bvec = np.concatenate(b_leaves)
    denom = float(np.linalg.norm(avec) * np.linalg.norm(bvec))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(avec, bvec) / denom)


class CKACPD(CPD):
    def _clean_policy_params(self) -> FrozenDict:
        return _strip_embedded_cka_state(self.policy.params)

    def _clean_policy(self) -> TrainState:
        return self.policy.replace(params=self._clean_policy_params())

    def _pool_to_checkpoint_dict(
        self,
        pool: list[FrozenDict] | tuple[FrozenDict, ...],
        base_params: FrozenDict,
    ) -> dict:
        return {
            str(index): _as_head_vector(vector, base_params)
            for index, vector in enumerate(pool)
        }

    def _checkpoint_dict_to_pool(
        self,
        pool_dict,
        base_params: FrozenDict,
    ) -> list[FrozenDict]:
        if pool_dict is None:
            return []
        return [
            _as_head_vector(pool_dict[key], base_params)
            for key in sorted(pool_dict, key=lambda item: int(item))
        ]

    def _commit_vector_for_mode(
        self,
        current_vector: FrozenDict,
        pool_vectors: tuple[FrozenDict, ...],
        beta: Array,
    ) -> FrozenDict:
        base_params = self.stats["cka_base_params"]
        mode = getattr(self.CPD_config_copy, "cka_delta_theta_mode", "T")
        if mode == "T":
            return _as_head_vector(current_vector, base_params)
        if mode == "TAT":
            historical_vector = _weighted_pool_vector(
                base_params,
                pool_vectors,
                beta,
            )
            return _to_frozen_dict(
                jax.tree_util.tree_map(
                    lambda current, historical: current + historical,
                    _to_plain_dict(_as_head_vector(current_vector, base_params)),
                    _to_plain_dict(historical_vector),
                )
            )
        raise ValueError(f"Unsupported cka_delta_theta_mode: {mode}")

    def _stats_with_committed_vector(
        self,
        vector: FrozenDict,
        alpha: np.ndarray,
        *,
        base_stats: dict | None = None,
    ) -> dict:
        stats = dict(self.stats if base_stats is None else base_stats)
        base_params = stats["cka_base_params"]
        pool = [
            _as_head_vector(vector, base_params)
            for vector in stats.get("cka_pool", [])
        ]

        max_size = int(getattr(self.CPD_config_copy, "cka_max_pool_size", 40))
        if max_size <= 0:
            raise ValueError("cka_max_pool_size must be positive.")
        if max_size == 1:
            pool = []
        elif len(pool) >= max_size:
            pool = self._merge_similar_vectors(pool, max_size - 1)
        vector = _as_head_vector(vector, base_params)
        pool.append(vector)

        stage_number = int(stats.get("cka_stage", 1)) + 1
        stage_key = f"stage{stage_number}"
        stage_vectors = dict(stats.get("cka_stage_vectors", {}))
        stage_alphas = dict(stats.get("cka_stage_alphas", {}))
        stage_vectors[stage_key] = vector
        stage_alphas[stage_key] = np.asarray(alpha, dtype=np.float32)

        stats["cka_pool"] = pool
        stats["cka_stage_vectors"] = stage_vectors
        stats["cka_stage_alphas"] = stage_alphas
        stats["cka_stage"] = stage_number
        return stats

    def _make_embedded_cka_state(self, stats: dict) -> dict:
        base_params = _strip_embedded_cka_state(stats["cka_base_params"])
        stage_key = f"stage{int(stats.get('cka_stage', 1))}"
        stage_alphas = stats.get("cka_stage_alphas", {})
        alpha = np.asarray(
            stage_alphas.get(stage_key, np.asarray([1.0], dtype=np.float32)),
            dtype=np.float32,
        )
        return {
            "base_params": base_params,
            "pool": self._pool_to_checkpoint_dict(
                stats.get("cka_pool", []),
                base_params,
            ),
            "stage_vectors": {
                str(key): _as_head_vector(value, base_params)
                for key, value in stats.get("cka_stage_vectors", {}).items()
            },
            "stage_alphas": {
                str(key): np.asarray(value, dtype=np.float32)
                for key, value in stats.get("cka_stage_alphas", {}).items()
            },
            "alpha": alpha,
            "cka_stage": np.asarray(int(stats.get("cka_stage", 1))),
            "step": np.asarray(int(stats.get("step", 0))),
            "delta_theta_mode": np.asarray(
                1 if getattr(self.CPD_config_copy, "cka_delta_theta_mode", "T") == "TAT" else 0
            ),
        }

    def _embed_cka_state_in_params(self, params: FrozenDict, stats: dict) -> FrozenDict:
        if "cka_base_params" not in stats:
            return _strip_embedded_cka_state(params)
        return _attach_embedded_cka_state(params, self._make_embedded_cka_state(stats))

    def _restore_cka_stats_from_policy_params(self) -> "CKACPD":
        clean_params, embedded_state = _split_embedded_cka_state(self.policy.params)
        if embedded_state is None:
            if clean_params is self.policy.params:
                return self
            return self.replace(policy=self.policy.replace(params=clean_params))

        stats = dict(self.stats)
        base_params = _strip_embedded_cka_state(embedded_state["base_params"])
        stats["cka_base_params"] = base_params
        pool = self._checkpoint_dict_to_pool(
            embedded_state.get("pool", None),
            base_params,
        )
        if not pool:
            pool = self._rebuild_pool_from_stage_vectors(
                dict(embedded_state.get("stage_vectors", {})),
                int(np.asarray(embedded_state.get("cka_stage", 1))),
                base_params,
            )
        stats["cka_pool"] = pool
        stats["cka_stage_vectors"] = {
            str(key): _as_head_vector(value, base_params)
            for key, value in embedded_state.get("stage_vectors", {}).items()
        }
        stage_alphas = {
            str(key): np.asarray(value, dtype=np.float32)
            for key, value in embedded_state.get("stage_alphas", {}).items()
        }
        restored_stage = int(np.asarray(embedded_state.get("cka_stage", stats.get("cka_stage", 1))))
        if not stage_alphas and "alpha" in embedded_state:
            stage_alphas[f"stage{restored_stage}"] = np.asarray(
                embedded_state["alpha"],
                dtype=np.float32,
            )
        stats["cka_stage_alphas"] = stage_alphas
        stats["cka_stage"] = restored_stage
        stats["step"] = max(
            int(stats.get("step", 0)),
            int(np.asarray(embedded_state.get("step", stats.get("step", 0)))),
        )
        return self.replace(
            policy=self.policy.replace(params=clean_params),
            stats=stats,
        )

    def _rebuild_pool_from_stage_vectors(
        self,
        stage_vectors: dict,
        target_stage: int,
        base_params: FrozenDict,
    ) -> list[FrozenDict]:
        pool = []
        max_size = int(getattr(self.CPD_config_copy, "cka_max_pool_size", 40))
        for stage_idx in range(1, target_stage + 1):
            stage_key = f"stage{stage_idx}"
            if stage_key not in stage_vectors:
                raise KeyError(
                    f"Cannot rebuild CKA pool: missing {stage_key} in embedded state."
                )
            if max_size <= 0:
                raise ValueError("cka_max_pool_size must be positive.")
            if max_size == 1:
                pool = []
            elif len(pool) >= max_size:
                pool = self._merge_similar_vectors(pool, max_size - 1)
            pool.append(_as_head_vector(stage_vectors[stage_key], base_params))
        return pool

    @override
    @staticmethod
    def initialize(config: CKACPDConfig, env_config: EnvConfig, seed: int = 42) -> "CKACPD":
        base = CPD.initialize(config, env_config, seed)
        return CKACPD(
            policy=base.policy,
            key=base.key,
            CPD_config_copy=base.CPD_config_copy,
            env_config_copy=base.env_config_copy,
            num_tasks=base.num_tasks,
            normalize_advantages=base.normalize_advantages,
            target_kl=base.target_kl,
            gamma=base.gamma,
            distill_loss=base.distill_loss,
            distill_epoch=base.distill_epoch,
            test_envs=base.test_envs,
            use_one_hot=base.use_one_hot,
            use_te=base.use_te,
            use_task_one_hot=base.use_task_one_hot,
            policy_kind=base.policy_kind,
            task_embed=base.task_embed,
            moe_vis=base.moe_vis,
            use_tanh=base.use_tanh,
            num_experts=base.num_experts,
            _param_mask=base._param_mask,
            stats=base.stats,
            use_task_id=False,
            task_router_loss_coef=1.0,
        )

    def compose_stage_policy(self, stage_number: int) -> "CKACPD":
        """Reconstruct the task/stage policy from CKA base, alpha, and vector."""
        model = self._restore_cka_stats_from_policy_params()
        if "cka_base_params" not in model.stats:
            return model
        if stage_number <= 1:
            return model.replace(
                policy=model.policy.replace(params=model.stats["cka_base_params"])
            )

        stage_key = f"stage{stage_number}"
        stage_vectors = model.stats.get("cka_stage_vectors", {})
        stage_alphas = model.stats.get("cka_stage_alphas", {})
        if stage_key not in stage_vectors or stage_key not in stage_alphas:
            return model

        base_params = model.stats["cka_base_params"]
        pool = tuple(
            _as_head_vector(vector, base_params)
            for vector in model.stats.get("cka_pool", [])
        )
        alpha = np.asarray(stage_alphas[stage_key], dtype=np.float32)
        if len(pool) < len(alpha):
            return model
        beta = jnp.log(jnp.asarray(alpha) + 1e-8)
        params = _compose_params(
            base_params,
            pool[: len(alpha)],
            beta,
            _as_head_vector(stage_vectors[stage_key], base_params),
        )
        return model.replace(policy=model.policy.replace(params=params))

    @override
    def sample_action(self, observation):
        model = self._restore_cka_stats_from_policy_params()
        self.stats.update(model.stats)
        clean_model = self.replace(
            policy=self.policy.replace(params=model.policy.params),
            stats=self.stats,
        )
        updated, action = CPD.sample_action(clean_model, observation)
        return self.replace(key=updated.key, stats=self.stats), action

    @override
    def eval_action(self, observations):
        model = self._restore_cka_stats_from_policy_params()
        self.stats.update(model.stats)
        clean_model = self.replace(
            policy=self.policy.replace(params=model.policy.params),
            stats=self.stats,
        )
        return CPD.eval_action(clean_model, observations)

    @override
    def train(
        self,
        config: OffPolicyTrainingConfig,
        envs,
        env_config: EnvConfig,
        run_timestamp: str | None = None,
        seed: int = 1,
        track: bool = True,
        checkpoint_manager=None,
        checkpoint_metadata=None,
        buffer_checkpoint=None,
        *,
        distillation_dataset: dict[str, Array] | None = None,
        learning_rate: float | None = None,
        batch_size: int | None = None,
        log_frequency: int = 100,
        save_frequency: int = 0,
        checkpoint_fn=None,
        **kwargs,
    ) -> Self:
        self = self._restore_cka_stats_from_policy_params()

        def run_cpd_update() -> Self:
            if distillation_dataset is None:
                raise ValueError("CKACPD.train requires a distillation_dataset.")
            lr = (
                self.CPD_config_copy.learning_rate
                if learning_rate is None
                else learning_rate
            )
            bsz = config.batch_size if batch_size is None else batch_size
            return CPD.update(
                self,
                distillation_dataset,
                learning_rate=lr,
                batch_size=bsz,
                wandb_enabled=track,
                max_update_steps=config.total_steps,
                log_frequency=log_frequency,
                save_frequency=save_frequency,
                plateau_threshold=kwargs.get("plateau_threshold", 0.0),
                plateau_patience=kwargs.get("plateau_patience", 3),
                plateau_scale=kwargs.get("plateau_scale", 0.1),
                checkpoint_fn=checkpoint_fn,
                warmup_step=kwargs.get("warmup_step", 0),
                post_warmup_freeze=kwargs.get("post_warmup_freeze", "gating"),
                old_num_experts=kwargs.get("old_num_experts", None),
            )[0]

        if distillation_dataset is None:
            raise ValueError("CKACPD.train requires a distillation_dataset.")

        has_base = "cka_base_params" in self.stats
        if not has_base:
            trained = run_cpd_update()
            stats = dict(trained.stats)
            clean_params = _strip_embedded_cka_state(trained.policy.params)
            stats["cka_base_params"] = clean_params
            null_vector = _tree_zeros_like(_get_policy_heads(clean_params))
            stats["cka_pool"] = [null_vector]
            stats["cka_stage_vectors"] = {"stage1": null_vector}
            stats["cka_stage_alphas"] = {"stage1": np.asarray([1.0], dtype=np.float32)}
            stats["cka_stage"] = 1
            print("[CKA-CPD] Stage 1 trained normally; committed policy as CKA base and null vector.")
            trained = trained.replace(
                policy=trained.policy.replace(
                    params=self._embed_cka_state_in_params(clean_params, stats)
                ),
                stats=stats,
            )
            if checkpoint_fn is not None:
                checkpoint_fn(trained, float("nan"))
            return trained

        return self.update(
            distillation_dataset,
            learning_rate=(
                self.CPD_config_copy.cka_learning_rate
                or learning_rate
                or self.CPD_config_copy.learning_rate
            ),
            alpha_learning_rate=(
                self.CPD_config_copy.cka_alpha_learning_rate
                or self.CPD_config_copy.cka_learning_rate
                or learning_rate
                or self.CPD_config_copy.learning_rate
            ),
            batch_size=batch_size or config.batch_size,
            wandb_enabled=track,
            max_update_steps=config.total_steps,
            log_frequency=log_frequency,
            save_frequency=save_frequency,
            checkpoint_fn=checkpoint_fn,
            append_knowledge_vector=kwargs.get("append_knowledge_vector", True),
            train_current_vector=kwargs.get("train_current_vector", True),
            active_pool_size=kwargs.get("active_pool_size", None),
            fixed_current_vector=kwargs.get("fixed_current_vector", None),
        )[0]

    def _append_knowledge_vector(
        self,
        vector: FrozenDict,
    ) -> dict:
        stats = dict(self.stats)
        base_params = stats["cka_base_params"]
        pool = [
            _as_head_vector(vector, base_params)
            for vector in stats.get("cka_pool", [])
        ]

        max_size = int(getattr(self.CPD_config_copy, "cka_max_pool_size", 40))
        if max_size <= 0:
            raise ValueError("cka_max_pool_size must be positive.")
        if max_size == 1:
            pool = []
        elif len(pool) >= max_size:
            pool = self._merge_similar_vectors(pool, max_size - 1)
        pool.append(_as_head_vector(vector, base_params))
        stats["cka_pool"] = pool
        stats["cka_stage"] = int(stats.get("cka_stage", 1)) + 1
        return stats

    @staticmethod
    def _merge_similar_vectors(pool: list[FrozenDict], max_size: int) -> list[FrozenDict]:
        pool = list(pool)
        while len(pool) > max_size:
            best_pair = (0, 1)
            best_sim = -float("inf")
            for i in range(len(pool)):
                for j in range(i + 1, len(pool)):
                    sim = _vector_cosine(pool[i], pool[j])
                    if sim > best_sim:
                        best_sim = sim
                        best_pair = (i, j)
            i, j = best_pair
            merged = _to_frozen_dict(
                jax.tree_util.tree_map(
                    lambda a, b: 0.5 * (a + b),
                    pool[i],
                    pool[j],
                )
            )
            pool = [vector for idx, vector in enumerate(pool) if idx not in {i, j}]
            pool.append(merged)
            print(f"[CKA-CPD] Merged pool vectors {i} and {j}; cosine={best_sim:.4f}.")
        return pool

    def update(
        self,
        distillation_dataset: dict[str, Array],
        learning_rate: float,
        alpha_learning_rate: float,
        batch_size: int = 256,
        wandb_enabled: bool = False,
        max_update_steps: int | None = None,
        log_frequency: int = 100,
        save_frequency: int = 0,
        checkpoint_fn=None,
        append_knowledge_vector: bool = True,
        train_current_vector: bool = True,
        active_pool_size: int | None = None,
        fixed_current_vector: FrozenDict | None = None,
    ) -> tuple[Self, LogDict]:
        self = self._restore_cka_stats_from_policy_params()
        observations = np.asarray(jax.device_get(distillation_dataset["observations"]))
        teacher_means = np.asarray(jax.device_get(distillation_dataset["action_means"]))
        teacher_stds = np.asarray(jax.device_get(distillation_dataset["action_stds"]))
        task_ids = distillation_dataset.get(
            "task_ids",
            distillation_dataset.get("task_id", None),
        )
        if task_ids is not None:
            task_ids = np.asarray(jax.device_get(task_ids)).reshape((-1,))

        base_params = _strip_embedded_cka_state(self.stats["cka_base_params"])
        all_pool_vectors = tuple(
            _as_head_vector(vector, base_params)
            for vector in self.stats.get("cka_pool", [])
        )
        if active_pool_size is not None:
            pool_vectors = all_pool_vectors[: int(active_pool_size)]
        else:
            pool_vectors = all_pool_vectors
        if not pool_vectors:
            pool_vectors = (_tree_zeros_like(_get_policy_heads(base_params)),)
        current_vector = (
            _tree_zeros_like(_get_policy_heads(base_params))
            if fixed_current_vector is None
            else _as_head_vector(fixed_current_vector, base_params)
        )

        stage_key = f"stage{int(self.stats.get('cka_stage', 1))}"
        stored_alpha = self.stats.get("cka_stage_alphas", {}).get(stage_key)
        if not append_knowledge_vector and stored_alpha is not None:
            alpha = np.asarray(stored_alpha, dtype=np.float32)
            if len(alpha) >= len(pool_vectors):
                alpha = alpha[: len(pool_vectors)]
            else:
                alpha = np.pad(
                    alpha,
                    (0, len(pool_vectors) - len(alpha)),
                    constant_values=1e-8,
                )
            alpha = alpha / max(float(np.sum(alpha)), 1e-8)
            beta = jnp.log(jnp.asarray(alpha, dtype=jnp.float32) + 1e-8)
        else:
            beta_key = jax.random.fold_in(self.key, int(self.stats.get("cka_stage", 1)))
            beta = jax.random.normal(
                beta_key,
                (len(pool_vectors),),
                dtype=jnp.float32,
            ) / max(1, len(pool_vectors))
        vector_label = "vector" if train_current_vector else "frozen"
        vector_labels = jax.tree_util.tree_map(lambda _: vector_label, current_vector)
        cka_tx = optax.multi_transform(
            {
                "vector": optax.adam(learning_rate),
                "frozen": optax.set_to_zero(),
                "beta": optax.adam(alpha_learning_rate),
            },
            {"vector": vector_labels, "beta": "beta"},
        )
        cka_state = TrainState.create(
            apply_fn=self.policy.apply_fn,
            params={
                "vector": current_vector,
                "beta": beta,
            },
            tx=cka_tx,
        )

        if "dropout_key" not in self.stats:
            self.stats["dropout_key"] = jax.random.PRNGKey(42)
        if "aux_loss_coef" not in self.stats:
            self.stats["aux_loss_coef"] = 0.1
        @jax.jit
        def loss_fn(cka_params: dict, batch: dict):
            params = _compose_params(
                base_params,
                pool_vectors,
                cka_params["beta"],
                cka_params["vector"],
            )
            dist, aux_info = self.policy.apply_fn(
                params,
                batch["observations"],
                deterministic=False,
                rngs={"dropout": self.stats["dropout_key"]},
            )
            aux_loss = aux_info.get("aux_loss", 0.0)
            expert_assign = aux_info.get("expert_assignments", None)
            expert_weight = aux_info.get("expert_weights", None)
            student_means = dist.mode()
            if self.distill_loss == "KL":
                teacher_dist = distrax.MultivariateNormalDiag(
                    loc=batch["action_means"],
                    scale_diag=batch["action_stds"],
                )
                raw = jnp.mean(distrax.Distribution.kl_divergence(dist, teacher_dist))
                raw_key = "losses/distill_kl_loss"
            else:
                raw = jnp.mean((student_means - batch["action_means"]) ** 2)
                raw_key = "losses/distill_mse_loss"
            loss = raw + self.stats["aux_loss_coef"] * aux_loss
            return loss, {
                raw_key: raw,
                "losses/aux_loss": self.stats["aux_loss_coef"] * aux_loss,
                "expert_assign": (expert_assign, expert_weight),
            }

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
        def update_step(state: TrainState, batch: dict):
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params, batch)
            state = state.apply_gradients(grads=grads)
            return state, loss, loss_only_aux(aux), expert_counts_from_aux(aux)

        @jax.jit
        def update_step_logged(state: TrainState, batch: dict):
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params, batch)
            state = state.apply_gradients(grads=grads)
            return state, loss, loss_only_aux(aux), aux["expert_assign"]

        @partial(jax.pmap, axis_name="devices")
        def update_step_pmap(state: TrainState, batch: dict):
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params, batch)
            grads = jax.lax.pmean(grads, axis_name="devices")
            state = state.apply_gradients(grads=grads)
            loss = jax.lax.pmean(loss, axis_name="devices")
            counts = expert_counts_from_aux(aux)
            counts = None if counts is None else jax.lax.psum(counts, axis_name="devices")
            return state, loss, loss_only_aux(aux), counts

        @partial(jax.pmap, axis_name="devices")
        def update_step_pmap_logged(state: TrainState, batch: dict):
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params, batch)
            grads = jax.lax.pmean(grads, axis_name="devices")
            state = state.apply_gradients(grads=grads)
            loss = jax.lax.pmean(loss, axis_name="devices")
            return state, loss, loss_only_aux(aux), aux["expert_assign"]

        total_size = observations.shape[0]
        num_update_devices = min(jax.local_device_count(), 4)
        use_parallel_update = num_update_devices > 1
        update_devices = jax.local_devices()[:num_update_devices]
        per_device_batch_size = batch_size
        global_batch_size = batch_size * num_update_devices if use_parallel_update else batch_size
        parallel_cka_state = None
        if use_parallel_update:
            parallel_cka_state = jax.device_put_replicated(
                cka_state,
                update_devices,
            )
            print(
                f"[CKA-CPD] Using pmap on {num_update_devices} GPU(s): "
                f"per_device_batch={per_device_batch_size}, global_batch={global_batch_size}"
            )
        else:
            print(f"[CKA-CPD] Using single GPU/CPU jit update: batch_size={global_batch_size}")

        def shard_batch(batch: dict) -> dict:
            return {
                key: (
                    None
                    if value is None
                    else value.reshape(
                        (num_update_devices, per_device_batch_size, *value.shape[1:])
                    )
                )
                for key, value in batch.items()
            }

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
            if parallel_cka_state is None:
                return cka_state
            return cka_state.replace(
                params=unreplicate_tree(parallel_cka_state.params),
                opt_state=unreplicate_tree(parallel_cka_state.opt_state),
            )

        total_update_steps = max_update_steps if max_update_steps is not None else self.distill_epoch
        key = self.key
        rng = np.random.default_rng(int(jax.device_get(key[0])))
        logs = defaultdict(list)
        recent_losses = []
        best_params = None
        best_vector = None
        best_beta = None
        update_steps_done = 0
        train_start = time.time()
        sample_seconds = 0.0
        transfer_seconds = 0.0
        update_seconds = 0.0
        stage_assignment_counts = None

        def composed_params_from_state(state: TrainState) -> FrozenDict:
            return _compose_params(
                base_params,
                pool_vectors,
                state.params["beta"],
                state.params["vector"],
            )

        def run_checkpoint() -> None:
            nonlocal best_params, best_vector, best_beta
            if checkpoint_fn is None:
                return
            current_state = state_for_eval()
            composed_params = composed_params_from_state(current_state)
            checkpoint_beta = jax.device_get(current_state.params["beta"])
            checkpoint_alpha = np.asarray(jax.nn.softmax(checkpoint_beta), dtype=np.float32)
            checkpoint_vector = self._commit_vector_for_mode(
                _to_frozen_dict(current_state.params["vector"]),
                pool_vectors,
                checkpoint_beta,
            )
            checkpoint_stats = self._stats_with_committed_vector(
                checkpoint_vector,
                checkpoint_alpha,
            )
            checkpoint_stats["step"] = int(self.stats.get("step", 0))
            params_with_state = self._embed_cka_state_in_params(
                composed_params,
                checkpoint_stats,
            )
            current_model = self.replace(
                policy=self.policy.replace(params=params_with_state),
                key=key,
                stats=checkpoint_stats,
            )
            best_params = composed_params
            best_vector = _to_frozen_dict(current_state.params["vector"])
            best_beta = checkpoint_beta
            checkpoint_fn(current_model, float("nan"))

        print(
            f"[CKA-CPD] buffer_size={total_size}, "
            f"per_device_batch={per_device_batch_size}, global_batch={global_batch_size}, "
            f"pool_size={len(pool_vectors)}, "
            f"update_steps={total_update_steps}"
        )
        for _ in range(total_update_steps):
            sample_start = time.time()
            indices = rng.choice(total_size, size=global_batch_size, replace=total_size < global_batch_size)
            batch_task_ids = task_ids[indices] if task_ids is not None else None
            batch = {
                "observations": observations[indices],
                "action_means": teacher_means[indices],
                "action_stds": teacher_stds[indices],
                "task_ids": None if batch_task_ids is None else batch_task_ids,
            }
            if use_parallel_update:
                batch = shard_batch(batch)
            sample_seconds += time.time() - sample_start

            transfer_start = time.time()
            batch = put_batch_on_devices(batch)
            transfer_seconds += time.time() - transfer_start

            update_start = time.time()
            step_after_update = int(self.stats.get("step", 0)) + 1
            needs_raw_expert_assign = (
                wandb_enabled
                and (
                    step_after_update % max(1, log_frequency) == 0
                    or (
                        self.moe_vis
                        and int(self.stats.get("step", 0)) % 100 == 0
                    )
                )
            )
            log_expert_assign = None
            log_expert_weight = None
            if use_parallel_update:
                if needs_raw_expert_assign:
                    parallel_cka_state, loss, aux_info, (expert_assign, expert_weight) = update_step_pmap_logged(
                        parallel_cka_state,
                        batch,
                    )
                    assignment_counts = None
                else:
                    parallel_cka_state, loss, aux_info, assignment_counts = update_step_pmap(
                        parallel_cka_state,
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
            elif needs_raw_expert_assign:
                cka_state, loss, aux_info, (expert_assign, expert_weight) = update_step_logged(cka_state, batch)
                loss = jax.block_until_ready(loss)
                log_expert_assign = expert_assign
                log_expert_weight = expert_weight
                assignment_counts = self._expert_assignment_counts(
                    log_expert_assign,
                    self.num_experts,
                )
            else:
                cka_state, loss, aux_info, assignment_counts = update_step(cka_state, batch)
                loss = jax.block_until_ready(loss)
                if assignment_counts is not None:
                    assignment_counts = np.asarray(jax.device_get(assignment_counts))
            update_seconds += time.time() - update_start

            if assignment_counts is not None:
                if stage_assignment_counts is None:
                    stage_assignment_counts = assignment_counts
                else:
                    stage_assignment_counts += assignment_counts

            if self.moe_vis and log_expert_assign is not None:
                self.log_expert_usage(
                    expert_assign,
                    expert_weight,
                    self.stats["step"],
                    wandb_enabled,
                )

            self.stats["step"] = int(self.stats.get("step", 0)) + 1
            self.stats["round_step"] = int(self.stats.get("round_step", 0)) + 1
            update_steps_done += 1
            recent_losses.append(loss)
            if self.stats["step"] % max(1, log_frequency) == 0:
                mean_loss = float(jax.device_get(jnp.mean(jnp.asarray(recent_losses))))
                recent_losses = []
                loss_logs = {
                    k: v for k, v in aux_info.items() if k.startswith("losses/")
                }
                loss_logs["losses/mean_recent_loss"] = mean_loss
                alpha = jax.nn.softmax(state_for_eval().params["beta"])
                loss_logs["cka/pool_size"] = len(pool_vectors)
                loss_logs["cka/alpha_entropy"] = float(
                    jax.device_get(-jnp.sum(alpha * jnp.log(alpha + 1e-8)))
                )
                loss_logs["cka/alpha_max"] = float(jax.device_get(jnp.max(alpha)))
                loss_logs["time/sample_seconds"] = sample_seconds
                loss_logs["time/transfer_seconds"] = transfer_seconds
                loss_logs["time/update_seconds"] = update_seconds
                loss_logs["charts/SPS"] = update_steps_done / max(time.time() - train_start, 1e-6)
                loss_logs["charts/global_batch_size"] = global_batch_size
                loss_logs["charts/num_update_devices"] = num_update_devices
                logs["distill/loss"].append(mean_loss)
                self.log_expert_assignment_heatmaps(
                    log_expert_assign,
                    batch_task_ids,
                    step=self.stats["step"],
                    wandb_enabled=wandb_enabled,
                    prefix="experts/train_assignment",
                )
                sample_seconds = 0.0
                transfer_seconds = 0.0
                update_seconds = 0.0
                print(
                    f"[CKA-CPD] update_step={update_steps_done}/{total_update_steps}, "
                    f"loss={mean_loss:.6f}, "
                    f"pool={len(pool_vectors)}"
                )
                if wandb_enabled:
                    wandb.log(loss_logs, step=self.stats["step"])
            if save_frequency > 0 and update_steps_done % save_frequency == 0:
                run_checkpoint()

        run_checkpoint()
        final_state = state_for_eval()
        final_params = best_params or composed_params_from_state(final_state)
        final_vector = (
            best_vector
            if best_vector is not None
            else _to_frozen_dict(final_state.params["vector"])
        )
        final_beta = (
            best_beta
            if best_beta is not None
            else jax.device_get(final_state.params["beta"])
        )
        updated = self.replace(
            policy=self.policy.replace(params=final_params),
            key=key,
        )
        final_alpha = np.asarray(jax.nn.softmax(final_beta), dtype=np.float32)
        vector = self._commit_vector_for_mode(final_vector, pool_vectors, final_beta)
        if append_knowledge_vector:
            stats = updated._stats_with_committed_vector(vector, final_alpha)
            stage_key = f"stage{int(stats.get('cka_stage', 1))}"
        else:
            stats = dict(updated.stats)
            stage_key = f"stage{int(stats.get('cka_stage', 1))}"
        stage_vectors = dict(stats.get("cka_stage_vectors", {}))
        stage_alphas = dict(stats.get("cka_stage_alphas", {}))
        if append_knowledge_vector:
            stage_vectors[stage_key] = vector
        stage_alphas[stage_key] = final_alpha
        stats["cka_stage_vectors"] = stage_vectors
        stats["cka_stage_alphas"] = stage_alphas
        if stage_assignment_counts is not None:
            total_counts = stage_assignment_counts.sum(axis=0)
            usage = total_counts / max(float(np.sum(total_counts)), 1.0)
            block_totals = np.maximum(
                stage_assignment_counts.sum(axis=1, keepdims=True),
                1.0,
            )
            stats["router_stage_assignment_counts"] = stage_assignment_counts
            stats["router_stage_usage"] = usage.astype(np.float32)
            stats["router_stage_block_usage"] = (
                stage_assignment_counts / block_totals
            ).astype(np.float32)
        updated = updated.replace(
            policy=updated.policy.replace(
                params=updated._embed_cka_state_in_params(final_params, stats)
            ),
            stats=stats,
        )
        final_logs = {"distill/loss": logs["distill/loss"][-1] if logs["distill/loss"] else 0.0}
        print(f"[CKA-CPD] Finished {update_steps_done} update steps.", final_logs)
        return updated, final_logs
