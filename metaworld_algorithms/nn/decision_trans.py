import dataclasses
import jax
import jax.numpy as jnp

from flax import linen
from flax.linen.initializers import lecun_normal, zeros
from typing import Any, Callable, Optional
from metaworld_algorithms.config.nn import NeuralNetworkConfig, DT_BlockConfig

@dataclasses.dataclass
class FeedForwardModel:
    init: Any
    apply: Any


class MaskedCausalAttention(linen.Module):
    h_dim: int
    max_T: int
    n_heads: int
    drop_p: float = 0.1
    dtype: Any = jnp.float32
    kernel_init: Callable[..., Any] = lecun_normal()
    bias_init: Callable[..., Any] = zeros
    deterministic: bool = False if drop_p > 0.0 else True

    def setup(self):
        
        actual_max_len = 3 * self.max_T 
        self.mask = jnp.tril(
            jnp.ones((actual_max_len, actual_max_len))
        ).reshape(1, 1, actual_max_len, actual_max_len)
        
    @linen.compact
    def __call__(self, src: jnp.ndarray) -> jnp.ndarray:
        B, T, C = src.shape # batch size, seq length, h_dim * n_heads
        N, D = self.n_heads, C // self.n_heads # N = num heads, D = attention dim
        
        # rearrange q, k, v as (B, N, T, D)
        q = linen.Dense(
            self.h_dim,
            dtype=self.dtype,
            kernel_init=self.kernel_init,
            bias_init=self.bias_init)(src).reshape(B, T, N, D).transpose(0, 2, 1, 3)
        k = linen.Dense(
            self.h_dim,
            dtype=self.dtype,
            kernel_init=self.kernel_init,
            bias_init=self.bias_init)(src).reshape(B, T, N, D).transpose(0, 2, 1, 3)
        v = linen.Dense(
            self.h_dim,
            dtype=self.dtype,
            kernel_init=self.kernel_init,
            bias_init=self.bias_init)(src).reshape(B, T, N, D).transpose(0, 2, 1, 3)
        
        # weights (B, N, T, T)
        weights = q @ k.transpose(0, 1, 3, 2) / jnp.sqrt(D)

        # causal mask applied to weights
        # mask == True --> weights, mask == False --> -jnp.inf
        weights = jnp.where(self.mask[..., :T, :T], weights, -jnp.inf)
        # normalize weights, all -inf -> 0 after softmax
        normalized_weights = jax.nn.softmax(weights, axis=-1)

        attention = linen.Dropout(
            rate=self.drop_p,
            deterministic=self.deterministic)(normalized_weights @ v)
        
        attention = attention.transpose(0, 2, 1, 3).reshape(B, T, N*D)

        projection = linen.Dense(
            self.h_dim,
            dtype=self.dtype,
            kernel_init=self.kernel_init,
            bias_init=self.bias_init)(attention)

        out = linen.Dropout(
            rate=self.drop_p,
            deterministic=self.deterministic)(projection)

        return out


class DT_Block(linen.Module):
    config : DT_BlockConfig

    @linen.compact
    def __call__(self, src: jnp.ndarray) -> jnp.ndarray:
        # Attention -> LayerNorm -> MLP -> LayerNorm
        src = src + MaskedCausalAttention(
            h_dim=self.config.h_dim,
            max_T=self.config.max_T,
            n_heads=self.config.n_heads,
            drop_p=self.config.drop_p,
        )(src) # residual
        src = linen.LayerNorm(dtype=self.config.dtype)(src)

        src2 = linen.Dense(
            self.config.h_dim*4,
            dtype=self.config.dtype,
            kernel_init=self.config.kernel_init,
            bias_init=self.config.bias_init)(src)
        src2 = jax.nn.gelu(src2)
        src2 = linen.Dense(
            self.config.h_dim,
            dtype=self.config.dtype,
            kernel_init=self.config.kernel_init,
            bias_init=self.config.bias_init)(src2)
        src2 = linen.Dropout(
            rate=self.config.drop_p,
            deterministic=self.config.deterministic)(src2)

        src = src + src2 # residual
        src = linen.LayerNorm(dtype=self.config.dtype)(src)
        return src

