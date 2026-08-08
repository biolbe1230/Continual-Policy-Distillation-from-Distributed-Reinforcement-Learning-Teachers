from functools import cached_property, partial

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
from jaxtyping import PyTree, PRNGKeyArray
from typing import Callable, Tuple

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    QValueFunctionConfig,
    RecurrentContinuousActionPolicyConfig,
    ValueFunctionConfig,
    SeqTransformerPolicyConfig,
    SeqMLPPolicyConfig,
    TaskEmbedderConfig,
    BRMoEPolicyConfig,
)
from metaworld_algorithms.config.utils import CellType, StdType
from metaworld_algorithms.nn.base import MLP
from metaworld_algorithms.nn import get_nn_arch_for_config
from metaworld_algorithms.nn.distributions import TanhMultivariateNormalDiag
from metaworld_algorithms.nn.initializers import uniform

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


class BRMoEPolicy(nn.Module):
    action_dim: int
    config: BRMoEPolicyConfig
    hidden_dim: int = 128
    seq_len: int = 20

    def setup(self):
        self.embed = nn.Dense(
            self.hidden_dim,
            kernel_init=self.config.kernel_init(),
            bias_init=self.config.bias_init(),
        )
        self.pos_embedding = self.param(
            "pos_embedding",
            nn.initializers.normal(stddev=0.02),
            (self.seq_len, self.hidden_dim),
        )
        self.layers = [
            get_nn_arch_for_config(self.config.network_config)(
                config=self.config.network_config,
            )
            for _ in range(self.config.block_depth)
        ]
        self.layer_norm = nn.LayerNorm(epsilon=1e-6, use_bias=True, use_scale=True)
        self.fc = nn.Sequential([
            nn.Dense(
                self.hidden_dim,
                kernel_init=self.config.kernel_init(),
                bias_init=self.config.bias_init(),
            ),
            nn.gelu,
            nn.Dense(
                self.hidden_dim,
                kernel_init=self.config.kernel_init(),
                bias_init=self.config.bias_init(),
            ),
            nn.gelu,
            nn.Dense(
                self.action_dim,
                kernel_init=self.config.kernel_init(),
                bias_init=self.config.bias_init(),
            ),
        ])
        self.log_head = nn.Sequential([
            nn.Dense(
                self.hidden_dim,
                kernel_init=nn.initializers.orthogonal(2**0.5),
                bias_init=nn.initializers.zeros,
            ),
            nn.gelu,
            nn.Dense(
                self.hidden_dim,
                kernel_init=nn.initializers.orthogonal(2**0.5),
                bias_init=nn.initializers.zeros,
            ),
            nn.gelu,
            nn.Dense(
                self.action_dim,
                kernel_init=nn.initializers.orthogonal(0.01),
                bias_init=nn.initializers.constant(-0.5),
            ),
        ])

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        task_ids: jax.Array | None = None,
        deterministic: bool = True,
    ) -> Tuple[distrax.Distribution, dict]:
        if x.ndim == 2:
            x = x[:, None, :]

        x = self.embed(x)
        x = x + self.pos_embedding[None, :, :]

        total_aux_loss = jnp.zeros((), dtype=x.dtype)
        total_task_router_loss = jnp.zeros((), dtype=x.dtype)
        all_expert_ids = []
        all_expert_weights = []
        all_router_ids = []
        all_router_weights = []
        all_router_entropy = []

        for layer in self.layers:
            x, layer_aux = layer(
                x,
                task_ids=task_ids,
                use_aux_loss=self.config.network_config.use_aux_loss,
                deterministic=deterministic,
            )
            total_aux_loss += layer_aux.get("aux_loss", 0.0)
            total_task_router_loss += layer_aux.get("task_router_loss", 0.0)
            all_expert_ids.append(layer_aux["expert_assignments"])
            all_expert_weights.append(layer_aux["expert_weights"])
            all_router_ids.append(layer_aux["router_assignments"])
            all_router_weights.append(layer_aux["router_weights"])
            all_router_entropy.append(layer_aux["router_entropy"])

        latent_x = self.layer_norm(x[:, -1, :])
        mean = self.fc(latent_x)
        log_std = self.log_head(latent_x)
        log_std = jnp.clip(log_std, self.config.log_std_min, self.config.log_std_max)
        std = jnp.exp(log_std)

        if self.config.use_tanh:
            policy_distribution = TanhMultivariateNormalDiag(
                loc=mean,
                scale_diag=std,
            )
        else:
            policy_distribution = distrax.MultivariateNormalDiag(
                loc=mean,
                scale_diag=std,
            )

        aux_info = {
            "aux_loss": total_aux_loss,
            "task_router_loss": total_task_router_loss,
            "expert_assignments": jnp.stack(all_expert_ids, axis=0),
            "expert_weights": jnp.stack(all_expert_weights, axis=0),
            "router_assignments": jnp.stack(all_router_ids, axis=0),
            "router_weights": jnp.stack(all_router_weights, axis=0),
            "router_entropy": jnp.stack(all_router_entropy, axis=0),
        }
        return policy_distribution, aux_info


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
    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = True,
        sample_weights: jax.Array | None = None,
    ) -> Tuple[distrax.Distribution, jax.Array]:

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
        all_router_probs = []
        all_dispatch_probs = []
        for layer in self.layers:
            # print(f"[SeqTrans] layer x shape: {x.shape}")
            layer_output = layer(
                x,
                use_aux_loss=self.config.network_config.use_aux_loss,
                deterministic=deterministic,
                sample_weights=sample_weights,
            )
            if len(layer_output) == 2:
                x, layer_aux = layer_output
                aux_loss = layer_aux.get("aux_loss", 0.0)
                expert_id = layer_aux.get("expert_assignments", None)
                expert_weight = layer_aux.get("expert_weights", None)
                router_probs = layer_aux.get("router_probs", None)
                dispatch_probs = layer_aux.get("dispatch_probs", None)
            else:
                x, aux_loss, expert_id, expert_weight = layer_output
                router_probs = None
                dispatch_probs = None
            # x: (B, seq_len, hidden_dim)
            all_expert_ids.append(expert_id)
            all_expert_weights.append(expert_weight)
            if router_probs is not None:
                all_router_probs.append(router_probs)
            if dispatch_probs is not None:
                all_dispatch_probs.append(dispatch_probs)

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
        if all_router_probs:
            aux_info["router_probs"] = jnp.stack(all_router_probs, axis=0)
        if all_dispatch_probs:
            aux_info["dispatch_probs"] = jnp.stack(all_dispatch_probs, axis=0)

        return policy_distribution, aux_info


class SeqMLPPolicy(nn.Module):
    """
    Central distillation policy with an MLP backbone and the same fc/log_head
    action heads used by SeqTransformerPolicy.
    """
    action_dim: int
    config: SeqMLPPolicyConfig
    hidden_dim: int = 128
    seq_len: int = 20

    def setup(self):
        self.embed = nn.Dense(
            self.hidden_dim,
            kernel_init=self.config.kernel_init(),
            bias_init=self.config.bias_init(),
        )

        self.pos_embedding = self.param(
            "pos_embedding",
            nn.initializers.normal(stddev=0.02),
            (self.seq_len, self.hidden_dim),
        )

        self.backbone = MLP(
            head_dim=self.hidden_dim,
            width=self.config.network_config.width,
            depth=self.config.network_config.depth,
            activation_fn=self.config.network_config.activation,
            kernel_init=self.config.network_config.kernel_init(),
            bias_init=self.config.network_config.bias_init(),
            use_bias=self.config.network_config.use_bias,
            activate_last=True,
            use_skip_connections=self.config.network_config.use_skip_connections,
            use_layer_norm=self.config.network_config.use_layer_norm,
        )

        self.layer_norm = nn.LayerNorm(epsilon=1e-6, use_bias=True, use_scale=True)

        self.fc = nn.Sequential([
            nn.Dense(
                self.hidden_dim,
                kernel_init=self.config.kernel_init(),
                bias_init=self.config.bias_init(),
            ),
            nn.gelu,
            nn.Dense(
                self.hidden_dim,
                kernel_init=self.config.kernel_init(),
                bias_init=self.config.bias_init(),
            ),
            nn.gelu,
            nn.Dense(
                self.action_dim,
                kernel_init=self.config.kernel_init(),
                bias_init=self.config.bias_init(),
            ),
        ])
        self.log_head = nn.Sequential([
            nn.Dense(
                self.hidden_dim,
                kernel_init=nn.initializers.orthogonal(2**0.5),
                bias_init=nn.initializers.zeros,
            ),
            nn.gelu,
            nn.Dense(
                self.hidden_dim,
                kernel_init=nn.initializers.orthogonal(2**0.5),
                bias_init=nn.initializers.zeros,
            ),
            nn.gelu,
            nn.Dense(
                self.action_dim,
                kernel_init=nn.initializers.orthogonal(0.01),
                bias_init=nn.initializers.constant(-0.5),
            ),
        ])

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = True,
    ) -> Tuple[distrax.Distribution, dict]:
        del deterministic
        if x.ndim == 2:
            x = x[:, None, :]

        x = self.embed(x)
        x = x + self.pos_embedding[None, :, :]
        x = x[:, -1, :]
        latent_x = self.layer_norm(self.backbone(x))

        mean = self.fc(latent_x)
        log_std = self.log_head(latent_x)
        log_std = jnp.clip(log_std, self.config.log_std_min, self.config.log_std_max)
        std = jnp.exp(log_std)

        if self.config.use_tanh:
            policy_distribution = TanhMultivariateNormalDiag(loc=mean, scale_diag=std)
        else:
            policy_distribution = distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)

        aux_info = {
            "aux_loss": 0.0,
            "expert_assignments": None,
            "expert_weights": None,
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
            layer_output = layer(x)
            x = layer_output[0]

        # 轨迹池化
        x = jnp.mean(x, axis=1)  # (B, hidden_dim)

        # 压缩为最终 task embedding
        task_embed_raw = self.proj_head(x)

        task_embed = task_embed_raw / (jnp.linalg.norm(task_embed_raw, axis=-1, keepdims=True) + 1e-8)

        return task_embed
