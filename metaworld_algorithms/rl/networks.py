from collections.abc import Callable
from functools import cached_property, partial

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
from jaxtyping import PyTree, PRNGKeyArray
from collections import defaultdict
from flax.linen.initializers import lecun_normal, zeros
from typing import Any, Callable, Optional, Tuple

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    QValueFunctionConfig,
    RecurrentContinuousActionPolicyConfig,
    ValueFunctionConfig,
    DistillTransformerPolicyConfig,
    SeqTransformerPolicyConfig,
    ContextTransformerConfig,
    DecisionTransformerConfig,
    SeqMOOREPolicyConfig,
    TaskEmbedderConfig,
)
from metaworld_algorithms.config.utils import CellType, StdType
from metaworld_algorithms.nn import get_nn_arch_for_config
from metaworld_algorithms.nn.distributions import TanhMultivariateNormalDiag
from metaworld_algorithms.nn.initializers import uniform

from typing import Tuple

class ContinuousActionPolicyTorso(nn.Module):
    """A Flax module representing the torso of the policy network for continous action spaces."""

    action_dim: int
    config: ContinuousActionPolicyConfig

    @nn.compact
    def __call__(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        mlp_head_dim = self.action_dim
        if self.config.std_type == StdType.MLP_HEAD:
            mlp_head_dim *= 2

        head_kernel_init = uniform(1e-3)
        if self.config.head_kernel_init is not None:
            head_kernel_init = self.config.head_kernel_init()

        head_bias_init = uniform(1e-3)
        if self.config.head_bias_init is not None:
            head_bias_init = self.config.head_bias_init()

        x = get_nn_arch_for_config(self.config.network_config)(
            config=self.config.network_config,
            head_dim=mlp_head_dim,
            head_kernel_init=head_kernel_init,
            head_bias_init=head_bias_init,
        )(x)

        if self.config.std_type == StdType.MLP_HEAD:
            mean, log_std = jnp.split(x, 2, axis=-1)
        elif self.config.std_type == StdType.PARAM:
            mean = x
            log_std = self.param(  # init std to 1
                "log_std", nn.initializers.zeros_init(), (self.action_dim,)
            )
            log_std = jnp.broadcast_to(log_std, mean.shape)
        else:
            raise ValueError("Invalid std_type: %s" % self.config.std_type)

        log_std = jnp.clip(
            log_std, min=self.config.log_std_min, max=self.config.log_std_max
        )
        std = jnp.exp(log_std)

        return mean, std


class ContinuousActionPolicy(nn.Module):
    """A Flax module representing the policy network for continous action spaces."""

    action_dim: int
    config: ContinuousActionPolicyConfig

    @nn.compact
    def __call__(self, x: jax.Array) -> distrax.Distribution:
        mean, std = ContinuousActionPolicyTorso(
            action_dim=self.action_dim, config=self.config
        )(x)

        if self.config.squash_tanh:
            return TanhMultivariateNormalDiag(loc=mean, scale_diag=std)
        return distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)


class GsdeContinuousActionPolicy(nn.Module):
    """Continuous policy that can expose a latent feature for gSDE evaluation."""

    action_dim: int
    config: ContinuousActionPolicyConfig

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        return_latent: bool = False,
    ) -> distrax.Distribution | tuple[distrax.Distribution, jax.Array]:
        network_config = self.config.network_config
        if not hasattr(network_config, "width") or not hasattr(network_config, "depth"):
            raise TypeError("GsdeContinuousActionPolicy currently expects a vanilla MLP network config.")

        for i in range(network_config.depth):
            x = nn.Dense(
                network_config.width,
                name=f"latent_layer_{i}",
                kernel_init=network_config.kernel_init(),
                bias_init=network_config.bias_init(),
                use_bias=network_config.use_bias,
            )(x)
            x = network_config.activation(x)
            if getattr(network_config, "use_layer_norm", False):
                x = nn.LayerNorm(name=f"latent_ln_{i}")(x)
            self.sow("intermediates", f"gsde_latent_layer_{i}", x)

        latent = x
        self.sow("intermediates", "gsde_latent", latent)
        mean = nn.Dense(
            self.action_dim,
            name="mean_head",
            kernel_init=uniform(1e-3),
            bias_init=uniform(1e-3),
            use_bias=network_config.use_bias,
        )(latent)

        if self.config.std_type == StdType.MLP_HEAD:
            log_std = nn.Dense(
                self.action_dim,
                name="log_std_head",
                kernel_init=uniform(1e-3),
                bias_init=uniform(1e-3),
                use_bias=network_config.use_bias,
            )(latent)
        elif self.config.std_type == StdType.PARAM:
            log_std = self.param("log_std", nn.initializers.zeros_init(), (self.action_dim,))
            log_std = jnp.broadcast_to(log_std, mean.shape)
        else:
            raise ValueError("Invalid std_type: %s" % self.config.std_type)

        log_std = jnp.clip(log_std, min=self.config.log_std_min, max=self.config.log_std_max)
        self.sow("intermediates", "gsde_mean", mean)
        self.sow("intermediates", "gsde_log_std", log_std)
        std = jnp.exp(log_std)

        if self.config.squash_tanh:
            dist = TanhMultivariateNormalDiag(loc=mean, scale_diag=std)
        else:
            dist = distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)

        if return_latent:
            return dist, latent
        return dist


class RecurrentContinuousActionPolicy(nn.Module):
    """A Flax module representing the policy network for continous action spaces."""

    action_dim: int
    config: RecurrentContinuousActionPolicyConfig

    def _get_cell(self, **kwargs) -> nn.RNNCellBase:
        cell_args = dict(
            features=self.config.network_config.width,
            kernel_init=self.config.network_config.kernel_init(),
            recurrent_kernel_init=self.config.network_config.recurrent_kernel_init(),
            bias_init=self.config.network_config.bias_init(),
        )
        if self.config.network_config.cell_type == CellType.GRU:
            cell_args["activation_fn"] = self.config.network_config.activation

        return self.config.network_config.cell_type(
            **cell_args,
            **kwargs,
        )

    def setup(self) -> None:
        # TODO: abstract this into a nn module?
        # Might be useful so we can support transformers instead etc

        self.encoder = None
        if self.config.encoder_config is not None:
            self.encoder = get_nn_arch_for_config(self.config.encoder_config)(
                config=self.config.encoder_config,
                head_dim=self.config.encoder_config.width,
                head_kernel_init=self.config.encoder_config.kernel_init(),
                head_bias_init=self.config.encoder_config.bias_init(),
                activate_last=True,
            )

        self.cell: nn.RNNCellBase = self._get_cell()

        def scan_fn(cell: nn.RNNCellBase, carry: jax.Array, x: jax.Array):
            carry, y = cell(carry, x)
            return carry, (carry, y)

        self.rnn = nn.scan(
            scan_fn,
            in_axes=0,
            out_axes=0,
            unroll=1,
            variable_broadcast="params",
            split_rngs={"params": False},
        )

        head_kernel_init = uniform(1e-3)
        if self.config.head_kernel_init is not None:
            head_kernel_init = self.config.head_kernel_init()

        head_bias_init = uniform(1e-3)
        if self.config.head_bias_init is not None:
            head_bias_init = self.config.head_bias_init()

        _Dense = partial(
            nn.Dense,
            kernel_init=head_kernel_init,
            bias_init=head_bias_init,
            use_bias=self.config.network_config.use_bias,
        )
        if self.config.std_type == StdType.MLP_HEAD:
            self.head = _Dense(self.action_dim * 2)
        elif self.config.std_type == StdType.PARAM:
            self.head = _Dense(self.action_dim)
            self.log_std = self.param(  # init std to 1
                "log_std", nn.initializers.zeros_init(), (self.action_dim,)
            )
        else:
            raise ValueError("Invalid std_type: %s" % self.config.std_type)

    def _process_head(self, x: jax.Array) -> distrax.Distribution:
        if self.config.activate_head:
            x = self.config.network_config.activation(x)

        if self.config.std_type == StdType.MLP_HEAD:
            mean, log_std = jnp.split(x, 2, axis=-1)
        elif self.config.std_type == StdType.PARAM:
            mean = x
            log_std = jnp.broadcast_to(self.log_std, mean.shape)
        else:
            raise ValueError("Invalid std_type: %s" % self.config.std_type)

        log_std = jnp.clip(
            log_std, min=self.config.log_std_min, max=self.config.log_std_max
        )
        std = jnp.exp(log_std)

        if self.config.squash_tanh:
            return TanhMultivariateNormalDiag(loc=mean, scale_diag=std)
        return distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)

    def initialize_carry(self, batch_size: int, key: PRNGKeyArray) -> jax.Array:
        # NOTE: Second dim doesn't matter in initialize_carry
        return self._get_cell(parent=None).initialize_carry(key, (batch_size, 1))

    def __call__(
        self, carry: jax.Array, x: jax.Array
    ) -> tuple[jax.Array, distrax.Distribution]:
        if self.encoder is not None:
            x = self.encoder(x)
            self.sow("intermediates", "encoder_out", x)
        carry, x = self.cell(carry, x)
        self.sow("intermediates", "rnn_cell", x)
        out = self._process_head(self.head(x))
        return carry, out

    def rollout(
        self,
        x: jax.Array,
        initial_carry: jax.Array,
    ) -> tuple[jax.Array, distrax.Distribution]:
        if self.encoder is not None:
            x = self.encoder(x)
            self.sow("intermediates", "encoder_out", x)

        _, (carries, x) = self.rnn(self.cell, initial_carry, x)
        self.sow("intermediates", "rnn_carries", carries)
        self.sow("intermediates", "rnn", x)
        out = self._process_head(self.head(x))
        return carries, out


class QValueFunction(nn.Module):
    """A Flax module approximating a Q-Value function."""

    config: QValueFunctionConfig

    @nn.compact
    def __call__(self, state: jax.Array, action: jax.Array) -> jax.Array:
        # NOTE: certain NN architectures that make use of task IDs will be looking for them
        # at the last N_TASKS dimensions of their input. So while normally concat(state,action) makes more sense
        # we'll go with (action, state) here
        x = jnp.concatenate((action, state), axis=-1)

        if not self.config.use_classification:
            return get_nn_arch_for_config(self.config.network_config)(
                config=self.config.network_config,
                head_dim=1,
                head_kernel_init=uniform(3e-3),
                head_bias_init=uniform(3e-3),
            )(x)
        else:
            raise NotImplementedError(
                "Value prediction as classification is not supported yet."
            )


class ValueFunction(nn.Module):
    """A Flax module approximating a Q-Value function."""

    config: ValueFunctionConfig

    @nn.compact
    def __call__(self, state: jax.Array) -> jax.Array:
        if not self.config.use_classification:
            return get_nn_arch_for_config(self.config.network_config)(
                config=self.config.network_config,
                head_dim=1,
                head_kernel_init=uniform(3e-3),
                head_bias_init=uniform(3e-3),
            )(state)
        else:
            raise NotImplementedError(
                "Value prediction as classification is not supported yet."
            )


class Ensemble(nn.Module):
    net_cls: nn.Module | Callable[..., nn.Module]
    num: int = 2

    @nn.compact
    def __call__(self, *args):
        ensemble = nn.vmap(
            self.net_cls,
            variable_axes={"params": 0, "intermediates": 0},
            split_rngs={"params": True, "dropout": True},
            in_axes=None,  # pyright: ignore [reportArgumentType]
            out_axes=0,
            axis_size=self.num,
        )
        return ensemble()(*args)


class EnsembleMDContinuousActionPolicy(nn.Module):
    """Ensemble ContinusActionPolicy where there is "multiple data" as input.
    That is, the in_axes in the vmap is not None, and axis 0 should correspond
    to the ensemble num."""

    # HACK: We need this rather than a truly generic EnsembleMD class cause of a bug
    # distrax when using vmap and MultivariateNormalDiag
    # - https://github.com/google-deepmind/distrax/issues/239
    # - https://github.com/google-deepmind/distrax/issues/276
    # Can probably just fix the bug and contribute upstream but this will do for now

    action_dim: int
    num: int
    config: ContinuousActionPolicyConfig

    @cached_property
    def _net_cls(self) -> Callable[..., nn.Module]:
        return partial(
            ContinuousActionPolicyTorso,
            action_dim=self.action_dim,
            config=self.config,
        )

    @nn.compact
    def __call__(self, x: jax.Array) -> distrax.Distribution:
        ensemble = nn.vmap(
            self._net_cls,
            variable_axes={"params": 0, "intermediates": 0},
            split_rngs={"params": True, "dropout": True},
            in_axes=0,
            out_axes=0,
            axis_size=self.num,
        )
        mean, std = ensemble(name="ensemble")(x)

        if self.config.squash_tanh:
            return TanhMultivariateNormalDiag(loc=mean, scale_diag=std)
        return distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)

    def init_single(self, rng: PRNGKeyArray, x: jax.Array) -> nn.FrozenDict | dict:
        return self._net_cls(parent=None).init(rng, x)

    def expand_params(self, params: nn.FrozenDict | dict) -> nn.FrozenDict:
        inner_params = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (self.num,) + x.shape), params
        )["params"]
        return nn.FrozenDict({"params": {"ensemble": inner_params}})


class EnsembleMD(nn.Module):
    """Ensemble where there is "multiple data" as input.
    That is, the in_axes in the vmap is not None, and axis 0 should correspond
    to the ensemble num."""

    net_cls: nn.Module | Callable[..., nn.Module]
    num: int

    @nn.compact
    def __call__(self, *args):
        ensemble = nn.vmap(
            self.net_cls,
            variable_axes={"params": 0, "intermediates": 0},
            split_rngs={"params": True, "dropout": True},
            in_axes=0,
            out_axes=0,
            axis_size=self.num,
        )
        return ensemble(name="ensemble")(*args)

    def expand_params(self, params: nn.FrozenDict | dict) -> nn.FrozenDict:
        inner_params = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (self.num,) + x.shape), params
        )["params"]
        return nn.FrozenDict({"params": {"ensemble": inner_params}})


class ContextTransformer(nn.Module):
    action_dim: int
    config: SeqTransformerPolicyConfig
    hidden_dim: int = 128   
    seq_len: int = 20
    max_num_tasks: int = 25
    def setup(self):
        self.embed = nn.Dense(
            self.hidden_dim,
            kernel_init=self.config.kernel_init(),
            bias_init=self.config.bias_init(),
        )

        self.pos_embedding = self.param(
            "pos_embedding",
            nn.initializers.normal(stddev=0.02),
            (self.seq_len, self.hidden_dim)
        )

        self.soft_token_pos_embedding = self.param(
            "soft_token_pos_embedding",
            nn.initializers.normal(stddev=0.02),
            (self.config.prompt_num, self.hidden_dim)
        )

        self.task_soft_tokens = self.param(
            "task_soft_tokens",
            nn.initializers.normal(stddev=0.02),
            (self.max_num_tasks, self.config.prompt_num, self.hidden_dim)
        )

        self.layers = [
            get_nn_arch_for_config(self.config.network_config)( config=self.config.network_config,) #head_dim=self.hidden_dim,
            for _ in range(self.config.block_depth)
        ]

        self.layer_norm = nn.LayerNorm(epsilon=1e-6, use_bias=True, use_scale=True)

        self.fc = nn.Sequential([
            nn.Dense(self.hidden_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
            nn.gelu,
            nn.Dense(self.hidden_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
            nn.gelu,
            nn.Dense(self.action_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
        ])
        self.log_head = nn.Sequential([
            nn.Dense(self.hidden_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
            nn.gelu,
            nn.Dense(self.hidden_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
            nn.gelu,
            nn.Dense(self.action_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
        ])
        # self.dropout = nn.Dropout(rate=0.1)

    @nn.compact
    def __call__(self, x: jax.Array, task_ids: jax.Array, deterministic: bool = True) -> Tuple[distrax.Distribution, jax.Array]:

        """
        x: shape (batch, seq_len, obs_dim)
        """
        # (B, L, obs_dim) -> (B, L, hidden_dim)
        x = self.embed(x)

        batch_soft_tokens = self.task_soft_tokens[task_ids]  # (B, 2, hidden_dim)     
        batch_soft_tokens = batch_soft_tokens + self.soft_token_pos_embedding[None, :, :]

        # learnable positional embedding
        x = x + self.pos_embedding[None, :, :]
        total_aux_loss = 0.0

        x = jnp.concatenate([batch_soft_tokens, x], axis=1)


        # transformer layers
        # print(self.config.network_config.use_aux_loss)
        all_expert_ids = []
        all_expert_weights = []
        for layer in self.layers:
            x, aux_loss, expert_id, expert_weight = layer(x, use_aux_loss=self.config.network_config.use_aux_loss, deterministic = deterministic) 
            # x: (B, seq_len, hidden_dim)
            all_expert_ids.append(expert_id)
            all_expert_weights.append(expert_weight)

            if aux_loss is None:
                aux_loss = 0
            total_aux_loss += aux_loss

        # 只取最后一个时间步的输出用于决策
        x = x[:, -1, :]   # (B, hidden_dim)
        x = self.layer_norm(x)
        # x = self.dropout(x, deterministic=deterministic)

        # policy head
        x = self.fc(x)    # (B, action_dim)

        mean = x

        log_std = self.log_head(x)
        log_std = jnp.clip(log_std, self.config.log_std_min, self.config.log_std_max)
        std = jnp.exp(log_std)


        policy_distribution = distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)

        stacked_expert_assign = jnp.stack(all_expert_ids, axis=0)  # (num_layers, B, seq_len, topk)
        stacked_expert_weights = jnp.stack(all_expert_weights, axis=0)  # (num_layers, B, seq_len, topk)

        # prepare aux info
        aux_info = {
            "aux_loss": total_aux_loss,
            "expert_assignments": stacked_expert_assign,
            "expert_weights": stacked_expert_weights,
            "prompt_norm": jnp.mean(jnp.linalg.norm(batch_soft_tokens, axis=-1))
        }

        return policy_distribution, aux_info



class DistillTransformerPolicy(nn.Module):
    """
    central model of distill RL, with SwitchTransformer as the backbone.
    """
    action_dim: int
    config: DistillTransformerPolicyConfig
    hidden_dim: int = 128   # 新增 hidden_dim 参数

    def setup(self):
        self.embed = nn.Dense(
            self.hidden_dim,
            kernel_init=self.config.kernel_init(),
            bias_init=self.config.bias_init(),
        )
        self.layers = [
            get_nn_arch_for_config(self.config.network_config)( config=self.config.network_config) #head_dim=self.hidden_dim,
            for _ in range(self.config.block_depth if self.config.block_depth is not None else 1)
        ]

        self.layer_norm = nn.LayerNorm(epsilon=1e-6, use_bias=False, use_scale=False)
        self.fc = nn.Sequential([
            nn.Dense(self.hidden_dim,
                    kernel_init=self.config.kernel_init(),
                    bias_init=self.config.bias_init()),
            nn.relu,
            nn.Dense(self.hidden_dim,
                    kernel_init=self.config.kernel_init(),
                    bias_init=self.config.bias_init()),
            nn.relu,
            nn.Dense(self.action_dim,
                    kernel_init=self.config.kernel_init(),
                    bias_init=self.config.bias_init()),
        ])

    @nn.compact
    def __call__(self, x: jax.Array) -> distrax.Distribution:
        # print(f"[DistillTrans] input x shape: {x.shape}")
        x = self.embed(x)

        if hasattr(self.config.network_config, 'use_aux_loss') and self.config.network_config.use_aux_loss is not None:
            for i, layer in enumerate(self.layers):
                x, aux_loss = layer(x)
                # print(f"[MoE layer {i}]: aux_loss = {aux_loss}")
        else:
            for layer in self.layers:
                x = layer(x)
        # print(f"[DistillTrans] after transformer x shape: {x.shape}")
        x = nn.softmax(x, axis=-1)
        x = self.layer_norm(x)
        x = self.fc(x)

        mean = x
        log_std = self.param(  # init std to 1
            "log_std", nn.initializers.zeros_init(), (self.action_dim,)
        )
        log_std = jnp.broadcast_to(log_std, mean.shape)

        log_std = jnp.clip(
            log_std, min=self.config.log_std_min, max=self.config.log_std_max
        )
        std = jnp.exp(log_std)

        return distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)



class SeqTransformerPolicy(nn.Module):
    """
    central model of distill RL, with SwitchTransformer as the backbone.
    """
    action_dim: int
    config: SeqTransformerPolicyConfig
    hidden_dim: int = 128   
    seq_len: int = 20

    def setup(self):
        # print(f"[SeqTrans] Init hidden dim={self.hidden_dim}, seq_len={self.seq_len}")
        self.embed = nn.Dense(
            self.hidden_dim,
            kernel_init=self.config.kernel_init(),
            bias_init=self.config.bias_init(),
        )

        self.pos_embedding = self.param(
            "pos_embedding",
            nn.initializers.normal(stddev=0.02),
            (self.seq_len, self.hidden_dim)
        )

        self.layers = [
            get_nn_arch_for_config(self.config.network_config)( config=self.config.network_config,) #head_dim=self.hidden_dim,
            for _ in range(self.config.block_depth)
        ]

        self.layer_norm = nn.LayerNorm(epsilon=1e-6, use_bias=True, use_scale=True)

        self.fc = nn.Sequential([
            nn.Dense(self.hidden_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
            nn.gelu,
            nn.Dense(self.hidden_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
            nn.gelu,
            nn.Dense(self.action_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
        ])
        self.log_head = nn.Sequential([
            nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(2**0.5), bias_init=nn.initializers.zeros),
            nn.gelu,
            nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(2**0.5), bias_init=nn.initializers.zeros),
            nn.gelu,
            nn.Dense(self.action_dim, kernel_init=nn.initializers.orthogonal(0.01), bias_init=nn.initializers.constant(-0.5)),
        ])
        # self.dropout = nn.Dropout(rate=0.1)

    @nn.compact
    def __call__(self, x: jax.Array, deterministic: bool = True) -> Tuple[distrax.Distribution, jax.Array]:

        """
        x: shape (batch, obs_dim) or (batch, seq_len, obs_dim)
        """
        if x.ndim == 2:
            x = x[:, None, :]

        # (B, L, obs_dim) -> (B, L, hidden_dim)
        # print(f"[SeqTrans] input x shape: {x.shape}")
        x = self.embed(x)
        
        # learnable positional embedding
        x = x + self.pos_embedding[None, :, :]
        total_aux_loss = 0.0

        # transformer layers
        # print(self.config.network_config.use_aux_loss)
        all_expert_ids = []
        all_expert_weights = []
        for layer in self.layers:
            # print(f"[SeqTrans] layer x shape: {x.shape}")
            x, aux_loss, expert_id, expert_weight = layer(x, use_aux_loss=self.config.network_config.use_aux_loss, deterministic = deterministic) 
            # x: (B, seq_len, hidden_dim)
            all_expert_ids.append(expert_id)
            all_expert_weights.append(expert_weight)

            if aux_loss is None:
                aux_loss = 0
            total_aux_loss += aux_loss

        # 只取最后一个时间步的输出用于决策
        x = x[:, -1, :]   # (B, hidden_dim)
        latent_x = self.layer_norm(x)
        # x = self.dropout(x, deterministic=deterministic)

        # policy head
        x = self.fc(latent_x)    # (B, action_dim)

        mean = x

        log_std = self.log_head(latent_x)
        log_std = jnp.clip(log_std, self.config.log_std_min, self.config.log_std_max)
        std = jnp.exp(log_std)
        
        if self.config.use_tanh == True:
            # # base normal distribution
            # base_dist = distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)
            # # elementwise tanh bijector
            # tanh_bijector = distrax.Block(distrax.Tanh(), ndims=1)
            # policy_distribution = distrax.Transformed(base_dist, tanh_bijector)
            policy_distribution = TanhMultivariateNormalDiag(loc=mean, scale_diag=std)
        else:
            policy_distribution = distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)

        stacked_expert_assign = jnp.stack(all_expert_ids, axis=0)  # (num_layers, B, seq_len, topk)
        stacked_expert_weights = jnp.stack(all_expert_weights, axis=0)  # (num_layers, B, seq_len, topk)

        # prepare aux info
        aux_info = {
            "aux_loss": total_aux_loss,
            "expert_assignments": stacked_expert_assign,
            "expert_weights": stacked_expert_weights,
        }

        return policy_distribution, aux_info


class SeqMOOREPolicy(nn.Module):
    action_dim: int
    config: SeqMOOREPolicyConfig  # 假设 config 已添加 block_depth: int（默认为 1 以兼容单层）
    hidden_dim: int = 128   
    seq_len: int = 20

    def setup(self):
        self.embed = nn.Dense(
            self.hidden_dim,
            kernel_init=self.config.kernel_init(),
            bias_init=self.config.bias_init(),
        )

        self.x_gating = nn.Sequential([
            nn.Dense(self.hidden_dim, kernel_init=self.config.kernel_init(), bias_init=self.config.bias_init()),
            nn.relu,
            nn.Dense(self.config.network_config.num_experts, kernel_init=self.config.kernel_init(), bias_init=self.config.bias_init()),
        ])

        self.task_gating = nn.Sequential([
            nn.Dense(self.hidden_dim, kernel_init=self.config.kernel_init(), bias_init=self.config.bias_init()),
            nn.relu,
            nn.Dense(self.config.network_config.num_experts, kernel_init=self.config.kernel_init(), bias_init=self.config.bias_init()),
        ])

        from metaworld_algorithms.nn.seq_moore import SwitchTransformerBlock
        self.layers = [
            get_nn_arch_for_config(self.config.network_config)( config=self.config.network_config, head_dim=self.hidden_dim,)
            for _ in range(self.config.block_depth)
        ]

        self.layer_norm = nn.LayerNorm(epsilon=1e-6, use_bias=True, use_scale=True)

        self.fc = nn.Sequential([
            nn.Dense(self.hidden_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
            nn.relu,
            nn.Dense(self.hidden_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
            nn.relu,
            nn.Dense(self.action_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
        ])
        self.log_head = nn.Sequential([
            nn.Dense(self.hidden_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
            nn.relu,
            nn.Dense(self.hidden_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
            nn.relu,
            nn.Dense(self.action_dim,
                     kernel_init=self.config.kernel_init(),
                     bias_init=self.config.bias_init()),
        ])

    @nn.compact
    def __call__(self, x: jax.Array, deterministic: bool = True) -> Tuple[distrax.Distribution, jax.Array]:
        if x.ndim == 2:
            x = x[:, None, :]  # (B, 1, num_experts + obs_dim)
        
        if self.config.use_te:
            task_embed = x[:, :, :self.config.network_config.num_experts]  # (B, L, num_experts)
            task_embed = jnp.mean(task_embed, axis=1)  # (B, num_experts)
            x = x[:, :, self.config.network_config.num_experts:]  # (B, L, obs_dim)
            task_proj = self.task_gating(task_embed)  # (B, num_experts)

        x = self.embed(x)  # (B, L, hidden_dim)
        
        # 初始化
        total_aux_loss = jnp.zeros((), dtype=x.dtype)
        all_expert_assignments = []
        all_expert_probs = []
        
        # 堆叠 Transformer blocks
        for layer in self.layers:
            x, aux_loss, expert_assignments, expert_probs = layer(
                x,
                use_aux_loss=self.config.network_config.use_aux_loss,
                deterministic=deterministic
            )
            total_aux_loss += aux_loss
            all_expert_assignments.append(expert_assignments)
            all_expert_probs.append(expert_probs)
        
        # 只取最后一个时间步的输出用于决策
        x = x[:, -1, :]  # (B, hidden_dim)
        
        x = self.layer_norm(x)

        if self.config.use_te:
            log_temp = self.param("task_softmax_log_temp", nn.initializers.zeros, ())  # scalar
            temp = jnp.exp(log_temp) + 1e-6
            head_gating = self.x_gating(x)  # (B, num_experts)
            gating_logits = (task_proj + head_gating) / temp
            gating = nn.softmax(gating_logits, axis=-1)  # (B, num_experts)

            mlp_head = self.action_dim if self.config.std_type == StdType.PARAM else self.action_dim * 2
            x = nn.vmap(
                nn.Dense,
                in_axes=None,
                out_axes=1, # (B, E, D)
                variable_axes={"params": 0, "intermediates": 1},
                split_rngs={"params": True, "dropout": True},
                axis_size=self.config.network_config.num_experts,
            )(
                mlp_head,
                kernel_init=self.config.kernel_init(),
                bias_init=self.config.bias_init(),
            )(x)

            x = jnp.einsum('bed,be->bd', x, gating)  # (B, action_dim)
        else:
            x = self.fc(x)
        
        # policy head
        if self.config.std_type == StdType.PARAM:
            mean = x  # (B, action_dim)
            log_std = self.param(  # init std to 1
                "log_std", nn.initializers.zeros_init(), (self.action_dim,)
            )
            log_std = jnp.broadcast_to(log_std, mean.shape)
        else:
            mean, log_std = jnp.split(x, 2, axis=-1)
        log_std = jnp.clip(log_std, self.config.log_std_min, self.config.log_std_max)
        std = jnp.exp(log_std)

        if self.config.use_tanh == True:
            policy_distribution = TanhMultivariateNormalDiag(loc=mean, scale_diag=std)
        else:
            policy_distribution = distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)

        # Stack aux info across layers (类似于 SwitchTransformer)
        stacked_expert_assignments = jnp.stack(all_expert_assignments, axis=0)  # (block_depth, bs, seq, 1)
        stacked_expert_probs = jnp.stack(all_expert_probs, axis=0)  # (block_depth, bs, seq, num_experts)

        aux_info = {
            "aux_loss": total_aux_loss,
            "expert_assignments": stacked_expert_assignments,
            "expert_weights": stacked_expert_probs,
        }

        return policy_distribution, aux_info


class TaskEmbedder(nn.Module):
    config: TaskEmbedderConfig

    def setup(self):
        self.state_embed = nn.Dense(self.config.hidden_dim)
        self.action_embed = nn.Dense(self.config.hidden_dim)
        self.reward_embed = nn.Dense(self.config.hidden_dim)
        initializer = nn.initializers.normal(stddev=0.02, dtype=jnp.float32)

        # token type embedding（区分 s/a/r）
        self.type_embedding = self.param(
            "type_embedding",
            initializer,
            (3, self.config.hidden_dim)
        )

        # 位置编码
        self.pos_embedding = self.param(
            "pos_embedding",
             initializer,
            (self.config.seq_len, self.config.hidden_dim)
        )

        # Transformer 层
        self.layers = [
            get_nn_arch_for_config(self.config.network_config)( config=self.config.network_config,) #head_dim=self.hidden_dim,
            for _ in range(self.config.block_depth)
        ]

        # 投影到最终 task embedding
        self.proj_head = nn.Sequential([
            nn.Dense(self.config.hidden_dim),
            nn.gelu,
            nn.Dense(self.config.embedding_dim)
        ])

    @nn.compact
    def __call__(self, s, a, r):
        """
        s: (B, L, state_dim)
        a: (B, L, action_dim)
        r: (B, L, reward_dim)
        """
        # (B, L, hidden_dim)
        s_emb = self.state_embed(s) + self.type_embedding[0]
        a_emb = self.action_embed(a) + self.type_embedding[1]
        r_emb = self.reward_embed(r) + self.type_embedding[2]

        # 拼接成 (B, 3L, hidden_dim)
        x = jnp.concatenate([s_emb, a_emb, r_emb], axis=1)
        # print(x.dtype)

        # 加上位置编码
        x = x + self.pos_embedding[None, :, :]
        # print(x.dtype)
        # 多层 Transformer 编码
        for layer in self.layers:
            x, _, _, _ = layer(x) # output: (x, aux_loss, expert_assign, expert_weight)

        # 轨迹池化
        x = jnp.mean(x, axis=1)  # (B, hidden_dim)

        # 压缩为最终 task embedding
        task_embed_raw = self.proj_head(x)

        task_embed = task_embed_raw / (jnp.linalg.norm(task_embed_raw, axis=-1, keepdims=True) + 1e-8)

        return task_embed


class DecisionTransformer(nn.Module):
    config: DecisionTransformerConfig

    state_dim: int = 39
    act_dim: int = 4

    def setup(self):
        self.input_seq_len = 2 * self.config.context_len
    
        self.layers = [
            get_nn_arch_for_config(self.config.network_config)( config=self.config.network_config) #head_dim=self.hidden_dim,
            for _ in range(self.config.block_depth if self.config.block_depth is not None else 1)
        ]

        self.pos_embedding = self.param(
            "pos_embedding",
            nn.initializers.normal(stddev=0.02),
            (self.input_seq_len, self.config.h_dim)
        )
        self.embed_state = nn.Dense(
            self.config.h_dim,
            dtype=self.config.dtype,
            kernel_init=self.config.kernel_init,
            bias_init=self.config.bias_init
        )
        self.embed_action = nn.Dense(
            self.config.h_dim,
            dtype=self.config.dtype,
            kernel_init=self.config.kernel_init,
            bias_init=self.config.bias_init
        )

        self.ln = nn.LayerNorm(dtype=self.config.dtype)


        self.predict_state = nn.Dense(
            self.state_dim,
            dtype=self.config.dtype,
            kernel_init=self.config.kernel_init,
            bias_init=self.config.bias_init
        )
        self.predict_action = nn.Dense(
            self.act_dim,
            dtype=self.config.dtype,
            kernel_init=self.config.kernel_init,
            bias_init=self.config.bias_init
        )
        self.token_type = self.param(
            "token_type",
            nn.initializers.normal(stddev=0.02),
            (2, self.config.h_dim)
        )

    @nn.compact
    def __call__(self,
                 states: jnp.ndarray,
                 actions: jnp.ndarray,
                 ) -> jnp.ndarray:
        B, T, _ = states.shape

        state_embeddings = self.embed_state(states) # (B, T, H)
        action_embeddings = self.embed_action(actions) # (B, T, H)


        h = jnp.stack(
            (state_embeddings, action_embeddings), axis=2
        )
        h = h.reshape(B, 2 * T, self.config.h_dim)

        token_type_idx = jnp.tile(jnp.array([0, 1]), T)
        pos_idx = jnp.repeat(jnp.arange(T), 2)
        h = h + self.pos_embedding[None, pos_idx, :] + self.token_type[token_type_idx][None, :, :]
        
        all_expert_assignments = []

        h = self.ln(h)
        total_aux_loss = 0.0
        all_expert_ids = []
        all_expert_weights = []

        for layer in self.layers:
            x, aux_loss, expert_id, expert_weight = layer(h, use_aux_loss=self.config.network_config.use_aux_loss)

            all_expert_ids.append(expert_id)
            all_expert_weights.append(expert_weight)

            total_aux_loss += aux_loss
        h = self.ln(h)
        

        h = h.reshape(B, T, 2, self.config.h_dim)

        state_preds  = self.predict_state(h[:, :, 1, :])
        action_preds = self.predict_action(h[:, :, 0, :])    
        # print(state_preds.shape, action_preds.shape)

        stacked_expert_assign = jnp.stack(all_expert_ids, axis=0)  # (num_layers, B, seq_len, topk)
        stacked_expert_weights = jnp.stack(all_expert_weights, axis=0)  # (num_layers, B, seq_len, topk)

        # prepare aux info
        aux_info = {
            "aux_loss": total_aux_loss,
            "expert_assignments": stacked_expert_assign,
            "expert_weights": stacked_expert_weights,
        }

        # 返回最后一个时间步的预测，(B, T, D) -> (B, D)
        return  action_preds[:, -1, :],aux_info
