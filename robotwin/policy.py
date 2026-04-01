"""
Self-contained SeqTransformerPolicy and SwitchTransformerBlock for RoboTwin.

Copied from metaworld_algorithms to avoid pulling in the entire (broken) import
chain.  Only the classes and configs needed for BC / CL training are included.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Optional, Tuple

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp


# ─────────────── Lightweight config replication ───────────────

class Initializer(enum.Enum):
    ZEROS = (lambda: jax.nn.initializers.zeros,)
    HE_NORMAL = (jax.nn.initializers.he_normal,)
    HE_UNIFORM = (jax.nn.initializers.he_uniform,)

    def __call__(self, *args, **kwargs):
        return self.value[0](*args, **kwargs)


@dataclass(frozen=True, kw_only=True)
class SwitchTransformerBlockConfig:
    dim: int = 256
    num_experts: int = 8
    num_heads: int = 4
    capacity_factor: float = 1.0
    mult: int = 4
    use_aux_loss: bool = False
    causal: bool = True
    dropout_rate: float = 0.05
    layer_norm_exp: bool = False


@dataclass(frozen=True)
class SeqTransformerPolicyConfig:
    use_aux_loss: bool = False
    block_depth: int = 3
    network_config: SwitchTransformerBlockConfig = SwitchTransformerBlockConfig()
    kernel_init: Initializer | None = Initializer.HE_UNIFORM
    bias_init: Initializer | None = Initializer.ZEROS
    log_std_min: float | None = -20.0
    log_std_max: float | None = 2.0
    use_tanh: bool = False
    # Multi-token mode: split obs into separate proprio / per-camera tokens
    multi_token: bool = False
    proprio_dim: int = 14
    per_cam_feat: int = 512
    num_cameras: int = 3


# ─────────────── Switch Transformer Building Blocks ───────────────

class FeedForward(nn.Module):
    dim: int
    mult: int = 4
    post_act_ln: bool = True
    dropout: float = 0.05
    no_bias: bool = False

    def setup(self):
        self.fc1 = nn.Dense(self.dim * self.mult, use_bias=not self.no_bias)
        self.fc2 = nn.Dense(self.dim, use_bias=not self.no_bias)
        self.dropout_layer = nn.Dropout(rate=self.dropout)
        if self.post_act_ln:
            self.post_ln = nn.LayerNorm()
        else:
            self.post_ln = None

    def __call__(self, x: jax.Array, deterministic: bool = True):
        x = self.fc1(x)
        x = jax.nn.gelu(x)
        if self.post_ln is not None:
            x = self.post_ln(x)
        x = self.dropout_layer(x, deterministic=deterministic)
        x = self.fc2(x)
        return x


class SwitchGate(nn.Module):
    num_experts: int
    capacity_factor: float = 1.0
    hidden_dim: int = 256

    def setup(self):
        self.fc = nn.Dense(self.num_experts)

    def __call__(self, x: jax.Array, use_aux_loss=False):
        x = self.fc(x)
        gate_scores = nn.softmax(x, axis=-1)
        top_k_value, top_k_indices = jax.lax.top_k(gate_scores, k=2)

        mask = jax.nn.one_hot(top_k_indices, self.num_experts, dtype=gate_scores.dtype)
        mask = jnp.sum(mask, axis=-2)
        masked_gate_scores = gate_scores * mask

        denominators = masked_gate_scores.sum(-1, keepdims=True) + 1e-6
        gate_scores = masked_gate_scores / denominators

        if use_aux_loss:
            aux_loss = self._compute_aux_loss(x, masked_gate_scores, top_k_indices)
            return gate_scores, aux_loss, top_k_indices
        return gate_scores, None, top_k_indices

    def _compute_aux_loss(self, gate_logits, masked_gate_scores, top_k_indices):
        B, L, E = gate_logits.shape
        topk = top_k_indices.shape[-1]
        gate_logits = gate_logits.reshape(B * L, E)
        masked_gate_scores = masked_gate_scores.reshape(B * L, E)
        top_k_indices = top_k_indices.reshape(B * L * topk)

        tokens_per_expert = jnp.bincount(top_k_indices, length=self.num_experts)
        importance_per_expert = jnp.sum(masked_gate_scores, axis=0)

        load_loss = jnp.var(tokens_per_expert.astype(jnp.float32)) / (
            jnp.mean(tokens_per_expert.astype(jnp.float32)) ** 2 + 1e-6
        )
        importance_loss = jnp.var(importance_per_expert) / (
            jnp.mean(importance_per_expert) ** 2 + 1e-6
        )
        return self.num_experts * (load_loss + importance_loss) / 2.0


class SwitchMoE(nn.Module):
    dim: int
    num_experts: int
    capacity_factor: float = 1.0
    mult: int = 4
    use_aux_loss: bool = True
    dropout: float = 0.05
    layer_norm_exp: bool = False

    def setup(self):
        self.experts = nn.vmap(
            FeedForward,
            variable_axes={"params": 0, "intermediates": 1},
            split_rngs={"params": True, "dropout": True},
            in_axes=(None, None),
            out_axes=-2,
            axis_size=self.num_experts,
        )(
            dim=self.dim,
            mult=self.mult,
            dropout=self.dropout,
            post_act_ln=self.layer_norm_exp,
        )
        self.gate = SwitchGate(
            num_experts=self.num_experts,
            capacity_factor=self.capacity_factor,
        )

    def __call__(self, x, use_aux_loss=False, deterministic=True):
        gate_scores, loss, top_k_indices = self.gate(x, use_aux_loss=use_aux_loss)
        expert_outputs = self.experts(x, deterministic)
        gate_scores = jnp.where(jnp.isnan(gate_scores), 0.0, gate_scores)
        expert_outputs = jnp.where(jnp.isnan(expert_outputs), 0.0, expert_outputs)
        gate_scores_expanded = jnp.expand_dims(gate_scores, axis=-1)
        moe_output = jnp.sum(gate_scores_expanded * expert_outputs, axis=-2)
        top_k_probs = jnp.take_along_axis(gate_scores, top_k_indices, axis=-1)
        return moe_output, loss, top_k_indices, top_k_probs


class SwitchTransformerBlock(nn.Module):
    config: SwitchTransformerBlockConfig

    def setup(self):
        self.attention = nn.MultiHeadAttention(
            num_heads=self.config.num_heads,
            qkv_features=self.config.dim,
            out_features=self.config.dim,
            kernel_init=nn.initializers.he_normal(),
            bias_init=nn.initializers.zeros,
            use_bias=True,
        )
        self.moe = SwitchMoE(
            dim=self.config.dim,
            mult=self.config.mult,
            num_experts=self.config.num_experts,
            layer_norm_exp=self.config.layer_norm_exp,
        )
        self.norm1 = nn.LayerNorm()
        self.norm2 = nn.LayerNorm()

    def __call__(self, x, deterministic=True, use_aux_loss=False, mask=None):
        normed_x = self.norm1(x)
        if mask is not None:
            attn_output = self.attention(normed_x, mask=mask, deterministic=deterministic)
        elif self.config.causal:
            causal_mask = nn.make_causal_mask(x[:, :, 0])
            attn_output = self.attention(normed_x, mask=causal_mask, deterministic=deterministic)
        else:
            attn_output = self.attention(normed_x, deterministic=deterministic)
        x = x + attn_output
        normed_x = self.norm2(x)
        moe_output, aux_loss, expert_assignments, expert_probs = self.moe(
            normed_x, use_aux_loss=use_aux_loss, deterministic=deterministic
        )
        x = x + moe_output
        return x, aux_loss, expert_assignments, expert_probs


# ─────────────── SeqTransformerPolicy ───────────────

class SeqTransformerPolicy(nn.Module):
    """Sequence Transformer Policy with MoE backbone.

    Identical to metaworld_algorithms.rl.networks.SeqTransformerPolicy but
    with a self-contained import chain.
    """
    action_dim: int
    config: SeqTransformerPolicyConfig
    hidden_dim: int = 256
    seq_len: int = 20
    chunk_size: int = 1

    @property
    def _tokens_per_step(self) -> int:
        if self.config.multi_token:
            return 1 + self.config.num_cameras   # proprio + N cameras
        return 1

    @property
    def _total_tokens(self) -> int:
        return self.seq_len * self._tokens_per_step

    def setup(self):
        if self.config.multi_token:
            # Separate embedding per modality
            self.proprio_embed = nn.Dense(
                self.hidden_dim,
                kernel_init=self.config.kernel_init(),
                bias_init=self.config.bias_init(),
            )
            self.cam_embed = nn.Dense(
                self.hidden_dim,
                kernel_init=self.config.kernel_init(),
                bias_init=self.config.bias_init(),
            )
            # Learned type embeddings: [cam_0, cam_1, ..., cam_N-1, proprio]
            self.type_embedding = self.param(
                "type_embedding",
                nn.initializers.normal(stddev=0.02),
                (self._tokens_per_step, self.hidden_dim),
            )
        else:
            self.embed = nn.Dense(
                self.hidden_dim,
                kernel_init=self.config.kernel_init(),
                bias_init=self.config.bias_init(),
            )
        self.pos_embedding = self.param(
            "pos_embedding",
            nn.initializers.normal(stddev=0.02),
            (self._total_tokens, self.hidden_dim),
        )
        self.layers = [
            SwitchTransformerBlock(config=self.config.network_config)
            for _ in range(self.config.block_depth)
        ]
        self.layer_norm = nn.LayerNorm(epsilon=1e-6, use_bias=True, use_scale=True)
        _out_dim = self.action_dim * self.chunk_size
        self.fc = nn.Sequential([
            nn.Dense(self.hidden_dim, kernel_init=self.config.kernel_init(), bias_init=self.config.bias_init()),
            nn.gelu,
            nn.Dense(self.hidden_dim, kernel_init=self.config.kernel_init(), bias_init=self.config.bias_init()),
            nn.gelu,
            nn.Dense(_out_dim, kernel_init=self.config.kernel_init(), bias_init=self.config.bias_init()),
        ])
        self.log_head = nn.Sequential([
            nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(2**0.5), bias_init=nn.initializers.zeros),
            nn.gelu,
            nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(2**0.5), bias_init=nn.initializers.zeros),
            nn.gelu,
            nn.Dense(_out_dim, kernel_init=nn.initializers.orthogonal(0.01), bias_init=nn.initializers.constant(-0.5)),
        ])

    def _embed_multi_token(self, x: jax.Array) -> jax.Array:
        """Split obs into per-modality tokens and embed separately.

        Input:  x  (B, S, obs_dim)  where obs_dim = proprio_dim + num_cameras * per_cam_feat
        Output: (B, S * tokens_per_step, hidden_dim)

        Token order per timestep: [cam_0, cam_1, ..., cam_{N-1}, proprio]
        so the last token of the full sequence is the proprio token of the
        last timestep — a natural readout position for action prediction.
        """
        B, S, _ = x.shape
        pd = self.config.proprio_dim
        ncam = self.config.num_cameras
        pcf = self.config.per_cam_feat

        proprio = x[:, :, :pd]                                       # (B, S, pd)
        cam_flat = x[:, :, pd:]                                      # (B, S, ncam*pcf)
        cam_per = cam_flat.reshape(B, S, ncam, pcf)                  # (B, S, ncam, pcf)

        proprio_tok = self.proprio_embed(proprio)                    # (B, S, H)
        cam_tok = self.cam_embed(cam_per)                            # (B, S, ncam, H)

        # Interleave: [cam_0, …, cam_{N-1}, proprio] per timestep
        proprio_tok_exp = proprio_tok[:, :, None, :]                 # (B, S, 1, H)
        all_tok = jnp.concatenate([cam_tok, proprio_tok_exp], axis=2)  # (B, S, ncam+1, H)
        all_tok = all_tok.reshape(B, S * (ncam + 1), self.hidden_dim)  # (B, S*(ncam+1), H)

        # Add type embeddings (tiled across timesteps)
        tps = self._tokens_per_step
        type_ids = jnp.tile(jnp.arange(tps), (S,))                  # (S*tps,)
        all_tok = all_tok + self.type_embedding[type_ids][None, :, :]

        return all_tok

    def _make_block_causal_mask(self, seq_len: int) -> jax.Array:
        """Block-causal mask: bidirectional within timestep, causal across timesteps."""
        tps = self._tokens_per_step
        L = seq_len * tps
        positions = jnp.arange(L)
        timesteps = positions // tps
        # Token i can attend to token j iff j's timestep <= i's timestep
        mask = timesteps[None, :] <= timesteps[:, None]  # (L, L)
        return mask[None, None, :, :]  # (1, 1, L, L)

    @nn.compact
    def __call__(self, x: jax.Array, deterministic: bool = True) -> Tuple[distrax.Distribution, dict]:
        if self.config.multi_token:
            B, S, _ = x.shape
            x = self._embed_multi_token(x)
            attn_mask = self._make_block_causal_mask(S)
        else:
            x = self.embed(x)
            attn_mask = None
        x = x + self.pos_embedding[None, :x.shape[1], :]

        total_aux_loss = 0.0
        all_expert_ids = []
        all_expert_weights = []
        for layer in self.layers:
            x, aux_loss, expert_id, expert_weight = layer(
                x, use_aux_loss=self.config.network_config.use_aux_loss, deterministic=deterministic,
                mask=attn_mask,
            )
            all_expert_ids.append(expert_id)
            all_expert_weights.append(expert_weight)
            if aux_loss is None:
                aux_loss = 0
            total_aux_loss += aux_loss

        x = x[:, -1, :]
        latent_x = self.layer_norm(x)

        mean = self.fc(latent_x)
        log_std = self.log_head(latent_x)
        log_std = jnp.clip(log_std, self.config.log_std_min, self.config.log_std_max)
        std = jnp.exp(log_std)

        if self.config.use_tanh:
            from distrax._src.distributions.mvn_diag import MultivariateNormalDiag
            base_dist = distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)
            tanh_bijector = distrax.Block(distrax.Tanh(), ndims=1)
            policy_distribution = distrax.Transformed(base_dist, tanh_bijector)
        else:
            policy_distribution = distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)

        stacked_expert_assign = jnp.stack(all_expert_ids, axis=0)
        stacked_expert_weights = jnp.stack(all_expert_weights, axis=0)

        aux_info = {
            "aux_loss": total_aux_loss,
            "expert_assignments": stacked_expert_assign,
            "expert_weights": stacked_expert_weights,
        }
        return policy_distribution, aux_info
