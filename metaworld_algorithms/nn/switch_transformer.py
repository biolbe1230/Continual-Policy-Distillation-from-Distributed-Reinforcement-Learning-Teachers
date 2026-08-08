from collections.abc import Callable
import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.debug import print as jprint
from typing import Optional, Tuple, Dict
from metaworld_algorithms.config.utils import Activation, Initializer
from metaworld_algorithms.config.nn import SwitchTransformerBlockConfig
from metaworld_algorithms.nn.utils import name_prefix
from metaworld_algorithms.config.envs import EnvConfig

# class FeedForward(nn.Module):
#     dim: int  # output dim
#     mult: int = 4
#     post_act_ln: bool = True
#     dropout: float = 0.05
#     no_bias: bool = False

#     def setup(self):
#         self.activation = Activation.GELU
#         self.fc1 = nn.Dense(self.dim * self.mult, use_bias=not self.no_bias)
#         self.fc2 = nn.Dense(self.dim, use_bias=not self.no_bias)
#         self.dropout_layer = nn.Dropout(rate=self.dropout)
#         if self.post_act_ln:
#             self.post_ln = nn.LayerNorm()
#         else:
#             self.post_ln = None

#     def __call__(self, x: jax.Array, deterministic: bool = True):
#         x = self.fc1(x)
#         x = self.activation(x)
#         if self.post_ln is not None:
#             x = self.post_ln(x)
#         x = self.dropout_layer(x, deterministic=deterministic)
#         x = self.fc2(x)
#         return x
            

class FeedForward(nn.Module):
    """单层 FFN（专家内部使用），避免 vmap scoping 问题"""
    dim: int
    mult: int = 4
    post_act_ln: bool = True
    dropout: float = 0.05
    no_bias: bool = False

    def setup(self):
        self.fc1 = nn.Dense(self.dim * self.mult, use_bias=not self.no_bias)
        self.fc2 = nn.Dense(self.dim * self.mult, use_bias=not self.no_bias)
        self.fc3 = nn.Dense(self.dim, use_bias=not self.no_bias)
        self.dropout_layer = nn.Dropout(rate=self.dropout)
        if self.post_act_ln:
            self.post_ln = nn.LayerNorm()
        else:
            self.post_ln = None

    def __call__(self, x: jax.Array, deterministic: bool = True):
        x = self.fc1(x)
        x = nn.gelu(x)
        dense_out = self.fc2(x)
        dense_out = nn.gelu(dense_out)
        x = x + dense_out  # 添加残差连接

        if self.post_ln is not None:
            x = self.post_ln(x)
        x = self.dropout_layer(x, deterministic=deterministic)
        x = self.fc3(x)
        return x


class SwitchGate(nn.Module):
    """SwitchGate for MoE in JAX"""
    num_experts: int
    capacity_factor: float = 1.0
    hidden_dim: int = 256

    def setup(self):
        self.fc = nn.Dense(self.num_experts)

    def __call__(
        self,
        x: jax.Array,
        use_aux_loss=False,
        sample_weights: jax.Array | None = None,
    ):
        # Compute gate scores for each expert
        x = self.fc(x)

        router_probs = nn.softmax(x, axis=-1)

        # find top-1
        top_k_value, top_k_indices = jax.lax.top_k(router_probs, k=2)

        # Mask to enforce sparsity
        mask = jax.nn.one_hot(top_k_indices, self.num_experts, dtype=router_probs.dtype)
        mask = jnp.sum(mask, axis=-2)  # shape: (batch_size, seq_len, num_experts)

        # Combine gating scores with the mask
        masked_gate_scores = router_probs * mask

        # Norm gate scores to sum to the capacity
        capacity = int(self.capacity_factor * (x.shape[0] * x.shape[1]) / self.num_experts)        
        denominators = (
            masked_gate_scores.sum(-1, keepdims=True) + 1e-6
        )
        dispatch_probs = masked_gate_scores / denominators

        if use_aux_loss:
            # jax.debug.print("here")
            aux_loss = self._compute_aux_loss(
                x,
                masked_gate_scores,
                top_k_indices,
                sample_weights=sample_weights,
            )
            return dispatch_probs, aux_loss, top_k_indices, router_probs

        return dispatch_probs, None, top_k_indices, router_probs


    def _compute_aux_loss(
        self,
        gate_logits,
        masked_gate_scores,
        top_k_indices,
        sample_weights: jax.Array | None = None,
    ):
        # print("compute_aux_loss",gate_logits.shape)
        B, L, E = gate_logits.shape
        topk = top_k_indices.shape[-1]
        
        gate_logits = gate_logits.reshape(B * L, E)
        masked_gate_scores = masked_gate_scores.reshape(B * L, E)
        top_k_indices = top_k_indices.reshape(B * L, topk)

        if sample_weights is None:
            token_weights = jnp.ones((B, L), dtype=masked_gate_scores.dtype)
        else:
            token_weights = jnp.asarray(sample_weights, dtype=masked_gate_scores.dtype)
            token_weights = token_weights.reshape((B,))
            token_weights = jnp.broadcast_to(token_weights[:, None], (B, L))
        token_weights = token_weights.reshape(B * L)

        
        # 计算每个专家接收到的 token 数量的分布 (Load)
        topk_mask = jax.nn.one_hot(
            top_k_indices,
            self.num_experts,
            dtype=masked_gate_scores.dtype,
        )
        tokens_per_expert = jnp.sum(
            topk_mask * token_weights[:, None, None],
            axis=(0, 1),
        )
        
        # 计算每个专家接收到的门控权重之和的分布 (Importance)
        importance_per_expert = jnp.sum(
            masked_gate_scores * token_weights[:, None],
            axis=0,
        )
        
        load_loss = jnp.var(tokens_per_expert.astype(jnp.float32)) / (jnp.mean(tokens_per_expert.astype(jnp.float32))**2 + 1e-6)
            
        importance_loss = jnp.var(importance_per_expert) / (jnp.mean(importance_per_expert)**2 + 1e-6)

        aux_loss = self.num_experts * (load_loss + importance_loss) / 2.0
        # print("load_loss:", load_loss,"importance_loss:", importance_loss, "aux_loss:", aux_loss)
        return aux_loss


class SwitchMoE(nn.Module):
    """Switched Mixture of Experts layer"""
    dim: int  # output dim
    num_experts: int
    capacity_factor: float = 1.0
    mult: int = 4
    depth: int = 3
    use_aux_loss: bool = True
    dropout: float = 0.05
    layer_norm_exp: bool = False

    def setup(self):
        """Initialize the experts and gate."""
        # parallelize over experts
        self.experts = nn.vmap(
            FeedForward,
            variable_axes={"params": 0, "intermediates": 1},
            split_rngs={"params": True, "dropout": True},
            in_axes=(None, None),  # pyright: ignore [reportArgumentType]
            out_axes=-2,
            axis_size=self.num_experts,
        )(
            dim=self.dim,
            mult=self.mult,
            dropout=self.dropout,
            post_act_ln=self.layer_norm_exp,
        )
        
        # Initialize the gate
        # print(f"[SwitchMoE] Initializing gate with {self.num_experts} experts")
        self.gate = SwitchGate(
            num_experts=self.num_experts,
            capacity_factor=self.capacity_factor
        )
    
    def __call__(
        self,
        x: jax.Array,
        use_aux_loss: bool = False,
        deterministic: bool = True,
        sample_weights: jax.Array | None = None,
    ):
        """
        Forward pass of the SwitchMoE module.
        """
        # x: (batch_size, seq_len, dim)
        # Get gate scores and auxiliary loss
        gate_scores, loss, top_k_indices, router_probs = self.gate(
            x,
            use_aux_loss=use_aux_loss,
            sample_weights=sample_weights,
        ) # (batch_size, seq_len, num_experts)
        
        # Get all expert outputs
        expert_outputs = self.experts(x, deterministic)  # (batch_size, seq_len, num_experts, dim)

        # Handle NaN values in gate scores and expert outputs
        gate_scores = jnp.where(jnp.isnan(gate_scores), 0.0, gate_scores)
        expert_outputs = jnp.where(jnp.isnan(expert_outputs), 0.0, expert_outputs)

        # Combine expert outputs using gate scores
        gate_scores_expanded = jnp.expand_dims(gate_scores, axis=-1)  # (batch_size, seq_len, num_experts, 1)
        moe_output = jnp.sum(gate_scores_expanded * expert_outputs, axis=-2) # (batch_size, seq_len, dim)

        top_k_probs = jnp.take_along_axis(gate_scores, top_k_indices, axis=-1)
        aux_info = {
            "aux_loss": loss,
            "expert_assignments": top_k_indices,
            "expert_weights": top_k_probs,
            "router_probs": router_probs,
            "dispatch_probs": gate_scores,
        }
        
        return moe_output, aux_info


class SwitchTransformerBlock(nn.Module):
    config: SwitchTransformerBlockConfig
    head_dim : int = 256
    def setup(self):
        # config init
        if self.config.capacity_factor is None:
            self.config.capacity_factor = 1.0

        # 使用 Flax 内置的多头注意力
        self.attention = nn.MultiHeadAttention(
            num_heads=self.config.num_heads,
            qkv_features=self.config.dim,
            out_features=self.config.dim,
            kernel_init=nn.initializers.he_normal(),
            bias_init=nn.initializers.zeros,
            use_bias=True,
        )
        
        # Switch MoE 前馈层
        self.moe = SwitchMoE(
            dim=self.config.dim,
            mult=self.config.mult,
            num_experts=self.config.num_experts,
            layer_norm_exp=self.config.layer_norm_exp,
            depth=self.config.depth,
        )
        # jax.debug.print("num experts: {x}", x=self.config.num_experts)
        # 层归一化
        self.norm1 = nn.LayerNorm()
        self.norm2 = nn.LayerNorm()

    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = True,
        use_aux_loss: bool = False,
        sample_weights: jax.Array | None = None,
    ):
        # print("deterministic:", deterministic)
        normed_x = self.norm1(x)
        if self.config.causal:
            causal_mask = nn.make_causal_mask(x[:, :, 0])
            attn_output = self.attention(normed_x, mask=causal_mask, deterministic=deterministic)
        else:
            attn_output = self.attention(normed_x, deterministic=deterministic)
        
        # Residual connection
        x = x + attn_output
        
        # Pre-Norm for MoE
        normed_x = self.norm2(x)
        moe_output, aux_info = self.moe(
            normed_x,
            use_aux_loss=use_aux_loss,
            deterministic=deterministic,
            sample_weights=sample_weights,
        )
        
        # Residual connection
        x = x + moe_output
        # jax.debug.print("shape{x}", x=expert_assignments.shape)
        # jax.debug.print("专家分配: {x}", x=expert_assignments)
        return x, aux_info


if __name__ == "__main__":
    from flax.traverse_util import flatten_dict
    from flax.core import unfreeze

    rng = {'params': jax.random.PRNGKey(0), 'dropout': jax.random.PRNGKey(1)}
    dummy_input = jnp.ones((10, 20, 256))

    block_config = SwitchTransformerBlockConfig()
    model = SwitchTransformerBlock(config=block_config)

    params = model.init(rng, dummy_input, deterministic=False, use_aux_loss=True)
    print(flatten_dict(unfreeze(params['params'])).keys())
