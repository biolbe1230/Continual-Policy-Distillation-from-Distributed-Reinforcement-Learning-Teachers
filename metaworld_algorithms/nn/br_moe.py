import flax.linen as nn
import jax
import jax.numpy as jnp

from metaworld_algorithms.config.nn import BRMoEBlockConfig


class AdapterExpert(nn.Module):
    dim: int
    hidden_dim: int
    dropout_rate: float = 0.05

    @nn.compact
    def __call__(self, x: jax.Array, deterministic: bool = True) -> jax.Array:
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.gelu(x)
        x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=deterministic)
        return nn.Dense(self.dim)(x)


class RouterNetwork(nn.Module):
    num_experts: int
    hidden_dim: int | None = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        if self.hidden_dim is not None and self.hidden_dim > 0:
            x = nn.Dense(self.hidden_dim)(x)
            x = nn.gelu(x)
        return nn.Dense(self.num_experts)(x)


class TaskPerceptron(nn.Module):
    hidden_dim: int | None = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        if self.hidden_dim is not None and self.hidden_dim > 0:
            x = nn.Dense(self.hidden_dim)(x)
            x = nn.gelu(x)
        return nn.Dense(2)(x)


class FeedForward(nn.Module):
    dim: int
    mult: int = 4
    dropout_rate: float = 0.05

    @nn.compact
    def __call__(self, x: jax.Array, deterministic: bool = True) -> jax.Array:
        x = nn.Dense(self.dim * self.mult)(x)
        x = nn.gelu(x)
        x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=deterministic)
        return nn.Dense(self.dim)(x)


class BRMoE(nn.Module):
    config: BRMoEBlockConfig

    def setup(self) -> None:
        self.task_perceptrons = nn.vmap(
            TaskPerceptron,
            variable_axes={"params": 0, "intermediates": 1},
            split_rngs={"params": True},
            in_axes=None,
            out_axes=-2,
            axis_size=self.config.num_task_routers,
        )(
            hidden_dim=self.config.router_hidden_dim,
            name="task_perceptrons",
        )
        self.expert_routers = nn.vmap(
            RouterNetwork,
            variable_axes={"params": 0, "intermediates": 1},
            split_rngs={"params": True},
            in_axes=None,
            out_axes=-2,
            axis_size=self.config.num_task_routers,
        )(
            num_experts=self.config.num_experts,
            hidden_dim=self.config.router_hidden_dim,
            name="expert_routers",
        )
        self.experts = nn.vmap(
            AdapterExpert,
            variable_axes={"params": 0, "intermediates": 1},
            split_rngs={"params": True, "dropout": True},
            in_axes=(None, None),
            out_axes=-2,
            axis_size=self.config.num_experts,
        )(
            dim=self.config.dim,
            hidden_dim=self.config.expert_hidden_dim,
            dropout_rate=self.config.dropout_rate,
            name="experts",
        )
        if self.config.use_shared_expert:
            self.shared_expert = AdapterExpert(
                dim=self.config.dim,
                hidden_dim=self.config.shared_hidden_dim,
                dropout_rate=self.config.dropout_rate,
                name="shared_expert",
            )
        else:
            self.shared_expert = None

    def _select_routers(
        self,
        selector_scores: jax.Array,
        task_ids: jax.Array | None,
    ) -> jax.Array:
        top_m = min(self.config.top_m_routers, self.config.num_task_routers)
        if (
            task_ids is not None
            and self.config.force_current_router_train
            and top_m > 0
        ):
            current = jnp.clip(task_ids, 0, self.config.num_task_routers - 1)
            current = current[:, None, None]
            current = jnp.broadcast_to(
                current,
                selector_scores.shape[:2] + (1,),
            )
            if top_m == 1:
                return current
            current_mask = jax.nn.one_hot(
                current[..., 0],
                self.config.num_task_routers,
                dtype=selector_scores.dtype,
            )
            masked_scores = jnp.where(current_mask > 0, -1e9, selector_scores)
            _, dynamic = jax.lax.top_k(masked_scores, k=top_m - 1)
            return jnp.concatenate([current, dynamic], axis=-1)

        _, selected = jax.lax.top_k(selector_scores, k=top_m)
        return selected

    def _task_router_loss(
        self,
        selector_scores: jax.Array,
        task_ids: jax.Array | None,
    ) -> jax.Array:
        if task_ids is None:
            return jnp.asarray(0.0, dtype=selector_scores.dtype)
        task_ids = jnp.clip(task_ids, 0, self.config.num_task_routers - 1)
        targets = jax.nn.one_hot(
            task_ids,
            self.config.num_task_routers,
            dtype=selector_scores.dtype,
        )
        targets = targets[:, None, :]
        log_probs = jax.nn.log_softmax(selector_scores, axis=-1)
        return -jnp.mean(jnp.sum(targets * log_probs, axis=-1))

    def _expert_aux_loss(
        self,
        expert_weights: jax.Array,
        expert_indices: jax.Array,
    ) -> jax.Array:
        flat_indices = expert_indices.reshape(-1)
        flat_weights = expert_weights.reshape(-1)
        tokens_per_expert = jnp.bincount(
            flat_indices,
            length=self.config.num_experts,
        ).astype(jnp.float32)
        importance_per_expert = jnp.bincount(
            flat_indices,
            weights=flat_weights,
            length=self.config.num_experts,
        ).astype(jnp.float32)
        load_loss = jnp.var(tokens_per_expert) / (
            jnp.mean(tokens_per_expert) ** 2 + 1e-6
        )
        importance_loss = jnp.var(importance_per_expert) / (
            jnp.mean(importance_per_expert) ** 2 + 1e-6
        )
        return self.config.num_experts * (load_loss + importance_loss) / 2.0

    def __call__(
        self,
        x: jax.Array,
        task_ids: jax.Array | None = None,
        deterministic: bool = True,
        use_aux_loss: bool = False,
    ) -> tuple[jax.Array, dict]:
        perceptron_logits = self.task_perceptrons(x)
        perceptron_probs = nn.softmax(perceptron_logits, axis=-1)
        selector_scores = perceptron_logits[..., 1]
        selected_routers = self._select_routers(selector_scores, task_ids)

        router_logits = self.expert_routers(x)
        router_indices = jnp.broadcast_to(
            selected_routers[..., None],
            selected_routers.shape + (self.config.num_experts,),
        )
        selected_router_logits = jnp.take_along_axis(
            router_logits,
            router_indices,
            axis=-2,
        )
        selected_router_probs = nn.softmax(selected_router_logits, axis=-1)

        top_k = min(self.config.top_k_experts, self.config.num_experts)
        top_k_values, top_k_indices = jax.lax.top_k(
            selected_router_probs,
            k=top_k,
        )
        top_k_weights = top_k_values / (
            jnp.sum(top_k_values, axis=-1, keepdims=True) + 1e-6
        )

        expert_outputs = self.experts(x, deterministic)
        expert_indices = jnp.broadcast_to(
            top_k_indices[..., None],
            top_k_indices.shape + (self.config.dim,),
        )
        expert_outputs = jnp.broadcast_to(
            expert_outputs[:, :, None, :, :],
            expert_outputs.shape[:2]
            + (selected_routers.shape[-1], self.config.num_experts, self.config.dim),
        )
        selected_expert_outputs = jnp.take_along_axis(
            expert_outputs,
            expert_indices,
            axis=-2,
        )
        router_outputs = jnp.sum(
            selected_expert_outputs * top_k_weights[..., None],
            axis=-2,
        )
        br_output = jnp.sum(router_outputs, axis=-2)
        if self.config.normalize_router_outputs and self.config.top_m_routers > 0:
            br_output = br_output / float(self.config.top_m_routers)

        if self.shared_expert is not None:
            br_output = br_output + self.shared_expert(x, deterministic)

        task_router_loss = self._task_router_loss(selector_scores, task_ids)
        aux_loss = (
            self._expert_aux_loss(top_k_weights, top_k_indices)
            if use_aux_loss
            else jnp.asarray(0.0, dtype=x.dtype)
        )
        aux_info = {
            "aux_loss": aux_loss,
            "task_router_loss": task_router_loss,
            "router_assignments": selected_routers,
            "router_weights": jnp.take_along_axis(
                nn.softmax(selector_scores, axis=-1),
                selected_routers,
                axis=-1,
            ),
            "router_entropy": -jnp.sum(
                perceptron_probs * jnp.log(perceptron_probs + 1e-8),
                axis=-1,
            ),
            "expert_assignments": top_k_indices,
            "expert_weights": top_k_weights,
        }
        return br_output, aux_info


class BRMoETransformerBlock(nn.Module):
    config: BRMoEBlockConfig

    def setup(self) -> None:
        self.attention = nn.MultiHeadAttention(
            num_heads=self.config.num_heads,
            qkv_features=self.config.dim,
            out_features=self.config.dim,
            kernel_init=nn.initializers.he_normal(),
            bias_init=nn.initializers.zeros,
            use_bias=True,
        )
        self.ffn = FeedForward(
            dim=self.config.dim,
            mult=self.config.mult,
            dropout_rate=self.config.dropout_rate,
            name="ffn",
        )
        self.br_moe = BRMoE(self.config, name="br_moe")
        self.norm1 = nn.LayerNorm()
        self.norm2 = nn.LayerNorm()

    def __call__(
        self,
        x: jax.Array,
        task_ids: jax.Array | None = None,
        deterministic: bool = True,
        use_aux_loss: bool = False,
    ) -> tuple[jax.Array, dict]:
        normed_x = self.norm1(x)
        if self.config.causal:
            causal_mask = nn.make_causal_mask(x[:, :, 0])
            attn_output = self.attention(
                normed_x,
                mask=causal_mask,
                deterministic=deterministic,
            )
        else:
            attn_output = self.attention(normed_x, deterministic=deterministic)
        za = x + attn_output

        zf = self.ffn(self.norm2(za), deterministic=deterministic) + za
        br_output, aux_info = self.br_moe(
            za,
            task_ids=task_ids,
            deterministic=deterministic,
            use_aux_loss=use_aux_loss,
        )
        return zf + br_output, aux_info
