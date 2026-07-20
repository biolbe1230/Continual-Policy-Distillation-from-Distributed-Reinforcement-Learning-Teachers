"""CKA-style continual policy distillation.

This variant keeps the original CPD evaluation/data interface, but after the
first stage it adapts only the SeqTransformerPolicy action head (``self.fc``)
through knowledge vectors. The effective policy parameters are:

    base_params with fc = base_fc + cumulative_vector + current_vector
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

    use_cka: bool = True
    cka_learning_rate: float | None = None
    cka_alpha_learning_rate: float | None = None
    cka_max_pool_size: int = 40
    cka_merge_threshold: float = 0.98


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
    cumulative_vector: FrozenDict,
    current_vector: FrozenDict,
) -> FrozenDict:
    base_fc = _get_policy_fc(base_params)
    cumulative_vector = _to_plain_dict(cumulative_vector)
    current_vector = _to_plain_dict(current_vector)

    fc_params = jax.tree_util.tree_map(
        lambda b, hist, cur: b + hist + cur,
        _to_plain_dict(base_fc),
        cumulative_vector,
        current_vector,
    )
    return _replace_policy_fc(base_params, fc_params)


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
        )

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
        eval_frequency: int = 0,
        eval_fn=None,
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
            return CPD.Sequpdate(
                self,
                distillation_dataset,
                learning_rate=lr,
                batch_size=bsz,
                wandb_enabled=track,
                max_update_steps=config.total_steps,
                log_frequency=log_frequency,
                eval_frequency=eval_frequency,
                plateau_threshold=kwargs.get("plateau_threshold", 0.0),
                plateau_patience=kwargs.get("plateau_patience", 3),
                plateau_scale=kwargs.get("plateau_scale", 0.1),
                eval_fn=eval_fn,
                checkpoint_fn=checkpoint_fn,
                warmup_step=kwargs.get("warmup_step", 0),
                post_warmup_freeze=kwargs.get("post_warmup_freeze", "gating"),
                old_num_experts=kwargs.get("old_num_experts", None),
            )[0]

        if not getattr(self.CPD_config_copy, "use_cka", True):
            return run_cpd_update()

        if distillation_dataset is None:
            raise ValueError("CKACPD.train requires a distillation_dataset.")

        has_base = "cka_base_params" in self.stats
        if not has_base:
            trained = run_cpd_update()
            stats = dict(trained.stats)
            stats["cka_base_params"] = trained.policy.params
            stats["cka_cumulative_vector"] = _tree_zeros_like(
                _get_policy_fc(trained.policy.params)
            )
            stats["cka_pool"] = []
            stats["cka_stage"] = 1
            print("[CKA-CPD] Stage 1 trained normally; committed policy as CKA base.")
            return trained.replace(stats=stats)

        return self.Sequpdate(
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
            eval_frequency=eval_frequency,
            eval_fn=eval_fn,
            checkpoint_fn=checkpoint_fn,
        )[0]

    def _append_knowledge_vector(self, vector: FrozenDict) -> dict:
        stats = dict(self.stats)
        pool = [_as_fc_vector(vector) for vector in stats.get("cka_pool", [])]
        cumulative_vector = stats.get("cka_cumulative_vector")
        if cumulative_vector is None:
            cumulative_vector = _tree_zeros_like(_get_policy_fc(stats["cka_base_params"]))
        else:
            cumulative_vector = _as_fc_vector(cumulative_vector)
        threshold = float(getattr(self.CPD_config_copy, "cka_merge_threshold", 0.98))
        merged = False
        for idx, old_vector in enumerate(pool):
            if _vector_cosine(vector, old_vector) >= threshold:
                pool[idx] = jax.tree_util.tree_map(lambda a, b: 0.5 * (a + b), old_vector, vector)
                merged = True
                print(f"[CKA-CPD] Merged current knowledge vector into pool index {idx}.")
                break
        if not merged:
            pool.append(vector)

        max_size = int(getattr(self.CPD_config_copy, "cka_max_pool_size", 40))
        if len(pool) > max_size:
            pool = pool[-max_size:]
        stats["cka_pool"] = pool
        stats["cka_cumulative_vector"] = _to_frozen_dict(
            jax.tree_util.tree_map(
                lambda hist, cur: hist + cur,
                _to_plain_dict(cumulative_vector),
                _to_plain_dict(vector),
            )
        )
        stats["cka_stage"] = int(stats.get("cka_stage", 1)) + 1
        return stats

    def Sequpdate(
        self,
        distillation_dataset: dict[str, Array],
        learning_rate: float,
        alpha_learning_rate: float,
        batch_size: int = 256,
        wandb_enabled: bool = False,
        max_update_steps: int | None = None,
        log_frequency: int = 100,
        eval_frequency: int = 0,
        eval_fn=None,
        checkpoint_fn=None,
    ) -> tuple[Self, LogDict]:
        observations = np.asarray(jax.device_get(distillation_dataset["observations"]))
        teacher_means = np.asarray(jax.device_get(distillation_dataset["action_means"]))
        teacher_stds = np.asarray(jax.device_get(distillation_dataset["action_stds"]))
        observations = observations.reshape((-1, observations.shape[-1]))
        teacher_means = teacher_means.reshape((-1, teacher_means.shape[-1]))
        teacher_stds = teacher_stds.reshape((-1, teacher_stds.shape[-1]))

        base_params = self.stats["cka_base_params"]
        cumulative_vector = self.stats.get("cka_cumulative_vector")
        if cumulative_vector is None:
            cumulative_vector = _fc_delta(self.policy.params, base_params)
        else:
            cumulative_vector = _as_fc_vector(cumulative_vector)
        current_vector = _tree_zeros_like(_get_policy_fc(base_params))

        del alpha_learning_rate
        cka_tx = optax.adam(learning_rate)
        cka_state = TrainState.create(
            apply_fn=self.policy.apply_fn,
            params={"vector": current_vector},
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
                cumulative_vector,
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
            mse = jnp.mean((student_means - batch["action_means"]) ** 2)
            if self.distill_loss == "KL":
                teacher_dist = distrax.MultivariateNormalDiag(
                    loc=batch["action_means"],
                    scale_diag=batch["action_stds"],
                )
                raw = jnp.mean(distrax.Distribution.kl_divergence(dist, teacher_dist))
                loss = raw + self.stats["aux_loss_coef"] * aux_loss
                raw_key = "losses/distill_kl_loss"
            elif self.distill_loss == "pureMSE":
                raw = mse
                loss = mse
                raw_key = "losses/distill_mse_loss"
            else:
                raw = mse
                loss = mse + self.stats["aux_loss_coef"] * aux_loss
                raw_key = "losses/distill_mse_loss"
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
        best_eval_score = -float("inf")
        best_params = None
        best_vector = None
        update_steps_done = 0
        train_start = time.time()
        sample_seconds = 0.0
        update_seconds = 0.0

        def composed_params_from_state(state: TrainState) -> FrozenDict:
            return _compose_params(
                base_params,
                cumulative_vector,
                state.params["vector"],
            )

        def run_eval_and_checkpoint() -> None:
            nonlocal best_eval_score, best_params, best_vector
            if eval_fn is None:
                return
            composed_params = composed_params_from_state(cka_state)
            current_model = self.replace(
                policy=self.policy.replace(params=composed_params),
                key=key,
            )
            start = time.time()
            eval_score, eval_logs = eval_fn(current_model)
            eval_logs["time/eval_seconds"] = time.time() - start
            if wandb_enabled:
                wandb.log(eval_logs, step=self.stats["step"])
            if eval_score > best_eval_score:
                best_eval_score = eval_score
                best_params = composed_params
                best_vector = _to_frozen_dict(cka_state.params["vector"])
                if checkpoint_fn is not None:
                    checkpoint_fn(current_model, eval_score)

        print(
            f"[CKA-CPD] buffer_size={total_size}, batch_size={batch_size}, "
            f"pool_size={len(self.stats.get('cka_pool', []))}, "
            f"update_steps={total_update_steps}"
        )
        for _ in range(total_update_steps):
            sample_start = time.time()
            indices = rng.choice(total_size, size=batch_size, replace=total_size < batch_size)
            batch = {
                "observations": jax.device_put(observations[indices]),
                "action_means": jax.device_put(teacher_means[indices]),
                "action_stds": jax.device_put(teacher_stds[indices]),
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
                loss_logs["cka/pool_size"] = len(self.stats.get("cka_pool", []))
                loss_logs["time/sample_seconds"] = sample_seconds
                loss_logs["time/update_seconds"] = update_seconds
                loss_logs["charts/SPS"] = update_steps_done / max(time.time() - train_start, 1e-6)
                logs["distill/loss"].append(mean_loss)
                sample_seconds = 0.0
                update_seconds = 0.0
                print(
                    f"[CKA-CPD] update_step={update_steps_done}/{total_update_steps}, "
                    f"loss={mean_loss:.6f}, "
                    f"pool={len(self.stats.get('cka_pool', []))}"
                )
                if wandb_enabled:
                    wandb.log(loss_logs, step=self.stats["step"])
            if eval_frequency > 0 and update_steps_done % eval_frequency == 0:
                run_eval_and_checkpoint()

        run_eval_and_checkpoint()
        final_params = best_params or composed_params_from_state(cka_state)
        final_vector = (
            best_vector
            if best_vector is not None
            else _to_frozen_dict(cka_state.params["vector"])
        )
        updated = self.replace(
            policy=self.policy.replace(params=final_params),
            key=key,
        )
        vector = final_vector
        stats = updated._append_knowledge_vector(vector)
        updated = updated.replace(stats=stats)
        final_logs = {"distill/loss": logs["distill/loss"][-1] if logs["distill/loss"] else 0.0}
        print(f"[CKA-CPD] Finished {update_steps_done} update steps.", final_logs)
        return updated, final_logs
