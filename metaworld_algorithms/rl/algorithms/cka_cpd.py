"""CKA-style continual policy distillation.

This variant keeps the original CPD evaluation/data interface. After the first
stage, the policy head (``self.fc``) is represented with CKA knowledge vectors,
while the shared Transformer/MoE backbone remains trainable on the current
stage data and ER samples. The effective policy parameters are:

    current_backbone with fc = base_fc + sum_j softmax(beta)_j * pool_j + current_vector
"""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self, override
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


def _has_wrapped_params(params: Mapping) -> bool:
    return "params" in params and isinstance(params["params"], Mapping)


def _get_policy_fc(params: FrozenDict) -> FrozenDict:
    params = _to_plain_dict(params)
    if _has_wrapped_params(params) and "fc" in params["params"]:
        return _to_frozen_dict(params["params"]["fc"])
    raise KeyError(
        "CKA-CPD expected SeqTransformerPolicy params to contain 'params/fc'."
    )


def _as_fc_vector(vector: FrozenDict) -> FrozenDict:
    vector = _to_plain_dict(vector)
    if _has_wrapped_params(vector) and "fc" in vector["params"]:
        return _to_frozen_dict(vector["params"]["fc"])
    if "fc" in vector:
        return _to_frozen_dict(vector["fc"])
    return _to_frozen_dict(vector)


def _replace_policy_fc(params: FrozenDict, fc_params: FrozenDict) -> FrozenDict:
    params = _to_plain_dict(params)
    if _has_wrapped_params(params) and "fc" in params["params"]:
        params["params"]["fc"] = _to_plain_dict(fc_params)
    else:
        raise KeyError(
            "CKA-CPD expected SeqTransformerPolicy params to contain 'params/fc'."
        )
    return _to_frozen_dict(params)


def _fc_delta(params: FrozenDict, base_params: FrozenDict) -> FrozenDict:
    return _to_frozen_dict(
        jax.tree_util.tree_map(
            lambda p, b: jnp.asarray(p) - jnp.asarray(b),
            _to_plain_dict(_get_policy_fc(params)),
            _to_plain_dict(_get_policy_fc(base_params)),
        )
    )


def _compose_params(
    base_params: FrozenDict,
    pool_vectors: tuple[FrozenDict, ...],
    beta: Array,
    current_vector: FrozenDict,
    template_params: FrozenDict | None = None,
) -> FrozenDict:
    base_fc = _get_policy_fc(base_params)
    current_vector = _to_plain_dict(current_vector)
    pool_vectors = tuple(_to_plain_dict(_as_fc_vector(vector)) for vector in pool_vectors)

    if pool_vectors:
        alpha = jax.nn.softmax(beta)

        def weighted_leaf(*leaves):
            stacked = jnp.stack(leaves, axis=0)
            return jnp.tensordot(alpha, stacked, axes=1)

        historical_vector = jax.tree_util.tree_map(weighted_leaf, *pool_vectors)
    else:
        historical_vector = _tree_zeros_like(base_fc)

    fc_params = jax.tree_util.tree_map(
        lambda b, hist, cur: b + hist + cur,
        _to_plain_dict(base_fc),
        _to_plain_dict(historical_vector),
        current_vector,
    )
    # CKA protects the head decomposition, but the template supplies the
    # current trainable shared backbone. This is the fuse_heads=True,
    # fuse_shared=False setting used by the reference implementation.
    return _replace_policy_fc(
        base_params if template_params is None else template_params,
        fc_params,
    )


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
        if "cka_base_params" not in self.stats:
            return self
        if stage_number <= 1:
            return self.replace(
                policy=self.policy.replace(params=self.stats["cka_base_params"])
            )

        stage_key = f"stage{stage_number}"
        stage_vectors = self.stats.get("cka_stage_vectors", {})
        stage_alphas = self.stats.get("cka_stage_alphas", {})
        if stage_key not in stage_vectors or stage_key not in stage_alphas:
            return self

        pool = tuple(_as_fc_vector(vector) for vector in self.stats.get("cka_pool", []))
        alpha = np.asarray(stage_alphas[stage_key], dtype=np.float32)
        if len(pool) < len(alpha):
            return self
        beta = jnp.log(jnp.asarray(alpha) + 1e-8)
        params = _compose_params(
            self.stats["cka_base_params"],
            pool[: len(alpha)],
            beta,
            _as_fc_vector(stage_vectors[stage_key]),
        )
        return self.replace(policy=self.policy.replace(params=params))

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
            stats["cka_base_params"] = trained.policy.params
            null_vector = _tree_zeros_like(_get_policy_fc(trained.policy.params))
            stats["cka_pool"] = [null_vector]
            stats["cka_stage_vectors"] = {"stage1": null_vector}
            stats["cka_stage_alphas"] = {"stage1": np.asarray([1.0], dtype=np.float32)}
            stats["cka_stage"] = 1
            print("[CKA-CPD] Stage 1 trained normally; committed policy as CKA base and null vector.")
            return trained.replace(stats=stats)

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
        pool = [_as_fc_vector(vector) for vector in stats.get("cka_pool", [])]

        max_size = int(getattr(self.CPD_config_copy, "cka_max_pool_size", 40))
        if max_size <= 0:
            raise ValueError("cka_max_pool_size must be positive.")
        if max_size == 1:
            pool = []
        elif len(pool) >= max_size:
            pool = self._merge_similar_vectors(pool, max_size - 1)
        pool.append(_as_fc_vector(vector))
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
        observations = np.asarray(jax.device_get(distillation_dataset["observations"]))
        teacher_means = np.asarray(jax.device_get(distillation_dataset["action_means"]))
        teacher_stds = np.asarray(jax.device_get(distillation_dataset["action_stds"]))
        task_ids = distillation_dataset.get(
            "task_ids",
            distillation_dataset.get("task_id", None),
        )
        if task_ids is not None:
            task_ids = np.asarray(jax.device_get(task_ids)).reshape((-1,))

        base_params = self.stats["cka_base_params"]
        all_pool_vectors = tuple(
            _as_fc_vector(vector)
            for vector in self.stats.get("cka_pool", [])
        )
        if active_pool_size is not None:
            pool_vectors = all_pool_vectors[: int(active_pool_size)]
        else:
            pool_vectors = all_pool_vectors
        if not pool_vectors:
            pool_vectors = (_tree_zeros_like(_get_policy_fc(base_params)),)
        current_vector = (
            _tree_zeros_like(_get_policy_fc(base_params))
            if fixed_current_vector is None
            else _as_fc_vector(fixed_current_vector)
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
        policy_labels = jax.tree_util.tree_map(lambda _: "shared", self.policy.params)
        vector_label = "vector" if train_current_vector else "frozen"
        vector_labels = jax.tree_util.tree_map(lambda _: vector_label, current_vector)
        cka_tx = optax.multi_transform(
            {
                "shared": optax.adam(learning_rate),
                "vector": optax.adam(learning_rate),
                "frozen": optax.set_to_zero(),
                "beta": optax.adam(alpha_learning_rate),
            },
            {"policy": policy_labels, "vector": vector_labels, "beta": "beta"},
        )
        cka_state = TrainState.create(
            apply_fn=self.policy.apply_fn,
            params={
                "policy": self.policy.params,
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
                template_params=cka_params["policy"],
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

        @jax.jit
        def update_step(state: TrainState, batch: dict):
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params, batch)
            state = state.apply_gradients(grads=grads)
            return state, loss, aux, aux["expert_assign"]

        total_size = observations.shape[0]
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
        update_seconds = 0.0

        def composed_params_from_state(state: TrainState) -> FrozenDict:
            return _compose_params(
                base_params,
                pool_vectors,
                state.params["beta"],
                state.params["vector"],
                template_params=state.params["policy"],
            )

        def run_checkpoint() -> None:
            nonlocal best_params, best_vector, best_beta
            if checkpoint_fn is None:
                return
            composed_params = composed_params_from_state(cka_state)
            current_model = self.replace(
                policy=self.policy.replace(params=composed_params),
                key=key,
            )
            best_params = composed_params
            best_vector = _to_frozen_dict(cka_state.params["vector"])
            best_beta = jax.device_get(cka_state.params["beta"])
            checkpoint_fn(current_model, float("nan"))

        print(
            f"[CKA-CPD] buffer_size={total_size}, batch_size={batch_size}, "
            f"pool_size={len(pool_vectors)}, "
            f"update_steps={total_update_steps}"
        )
        for _ in range(total_update_steps):
            sample_start = time.time()
            indices = rng.choice(total_size, size=batch_size, replace=total_size < batch_size)
            batch_task_ids = task_ids[indices] if task_ids is not None else None
            batch = {
                "observations": jax.device_put(observations[indices]),
                "action_means": jax.device_put(teacher_means[indices]),
                "action_stds": jax.device_put(teacher_stds[indices]),
                "task_ids": None if batch_task_ids is None else jax.device_put(batch_task_ids),
            }
            sample_seconds += time.time() - sample_start
            update_start = time.time()
            cka_state, loss, aux_info, (expert_assign, expert_weight) = update_step(cka_state, batch)
            loss = jax.block_until_ready(loss)
            update_seconds += time.time() - update_start

            if self.moe_vis:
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
                alpha = jax.nn.softmax(cka_state.params["beta"])
                loss_logs["cka/pool_size"] = len(pool_vectors)
                loss_logs["cka/alpha_entropy"] = float(
                    jax.device_get(-jnp.sum(alpha * jnp.log(alpha + 1e-8)))
                )
                loss_logs["cka/alpha_max"] = float(jax.device_get(jnp.max(alpha)))
                loss_logs["time/sample_seconds"] = sample_seconds
                loss_logs["time/update_seconds"] = update_seconds
                loss_logs["charts/SPS"] = update_steps_done / max(time.time() - train_start, 1e-6)
                logs["distill/loss"].append(mean_loss)
                self.log_expert_assignment_heatmaps(
                    expert_assign,
                    batch_task_ids,
                    step=self.stats["step"],
                    wandb_enabled=wandb_enabled,
                    prefix="cka/experts/train_assignment",
                )
                sample_seconds = 0.0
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
        final_params = best_params or composed_params_from_state(cka_state)
        final_vector = (
            best_vector
            if best_vector is not None
            else _to_frozen_dict(cka_state.params["vector"])
        )
        final_beta = (
            best_beta
            if best_beta is not None
            else jax.device_get(cka_state.params["beta"])
        )
        updated = self.replace(
            policy=self.policy.replace(params=final_params),
            key=key,
        )
        final_alpha = np.asarray(jax.nn.softmax(final_beta), dtype=np.float32)
        vector = final_vector
        if append_knowledge_vector:
            stats = updated._append_knowledge_vector(vector)
            stage_key = f"stage{int(self.stats.get('cka_stage', 1)) + 1}"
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
        updated = updated.replace(stats=stats)
        final_logs = {"distill/loss": logs["distill/loss"][-1] if logs["distill/loss"] else 0.0}
        print(f"[CKA-CPD] Finished {update_steps_done} update steps.", final_logs)
        return updated, final_logs
