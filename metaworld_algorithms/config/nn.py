from dataclasses import dataclass

from .optim import OptimizerConfig
from .utils import Activation, CellType, Initializer
import jax.numpy as jnp
from typing import Any, Callable, Optional
from flax.linen.initializers import lecun_normal, zeros


@dataclass(frozen=True, kw_only=True)
class NeuralNetworkConfig:
    width: int = 400
    """The number of neurons in the hidden layers."""

    depth: int = 3
    """The number of hidden layers."""

    kernel_init: Initializer = Initializer.HE_UNIFORM
    """The initializer to use for hidden layer weights."""
    # TODO: How to pass arguments to kernel_init

    bias_init: Initializer = Initializer.ZEROS
    """The initializer to use for hidden layer biases."""
    # TODO: How to pass arguments to bias_init

    use_bias: bool = True
    """Whether or not to use bias terms across the network."""

    activation: Activation = Activation.ReLU
    """The activation function to use."""

    optimizer: OptimizerConfig = OptimizerConfig()
    """The optimizer to use for the network."""


@dataclass(frozen=True, kw_only=True)
class RecurrentNeuralNetworkConfig:
    width: int = 256
    """The dimension of the recurrent layer and the hidden state."""

    cell_type: CellType = CellType.GRU
    """The type of recurrent cell to use."""

    recurrent_kernel_init: Initializer = Initializer.HE_UNIFORM
    """The initializer to use for the recurrent layer weights."""

    kernel_init: Initializer = Initializer.HE_UNIFORM
    """The initializer to use for the recurrent layer weights."""

    bias_init: Initializer = Initializer.ZEROS
    """The initializer to use for the recurrent layer biases."""

    use_bias: bool = True
    """Whether or not to use bias terms across the network."""

    carry_init: Initializer = Initializer.ZEROS
    """The initializer to use for the recurrent carry."""

    activation: Activation = Activation.ReLU
    """The activation function to use after the recurrent layer."""

    optimizer: OptimizerConfig = OptimizerConfig()
    """The optimizer to use for the whole network."""


@dataclass(frozen=True, kw_only=True)
class VanillaNetworkConfig(NeuralNetworkConfig):
    use_skip_connections: bool = False
    """Whether or not to use skip connections."""

    use_layer_norm: bool = False
    """Whether or not to use layer normalization."""


@dataclass(frozen=True, kw_only=True)
class MultiHeadConfig(NeuralNetworkConfig):
    num_tasks: int
    """The number of tasks (used for extracting the task IDs & to determine the number of heads)."""


@dataclass(frozen=True, kw_only=True)
class SoftModulesConfig(NeuralNetworkConfig):
    num_tasks: int
    """The number of tasks (used for extracting the task IDs)."""

    width: int = 256
    """The number of neurons in the Dense layers around the network."""

    module_width: int = 256
    """The number of neurons in each module in the Base Policy Network. `d` in the paper."""

    depth: int = 2
    """The number of Base Policy Network modules layers."""
    # 2 for MT10, 4 for MT50

    num_modules: int = 2
    """The number of modules to use in each Base Policy Network layer."""
    # 2 for MT10, 4 for MT50

    embedding_dim: int = 400
    """The dimension of the observation / task index embedding. `D` in the paper."""


@dataclass(frozen=True, kw_only=True)
class PaCoConfig(NeuralNetworkConfig):
    num_tasks: int
    """The number of tasks (used for extracting the task IDs)."""

    num_parameter_sets: int = 5
    """The number of parameter sets. `K` in the paper."""


@dataclass(frozen=True, kw_only=True)
class CAREConfig(NeuralNetworkConfig):
    num_tasks: int
    """The number of tasks (used for extracting the task IDs)."""

    encoder_width: int = 50
    """The width of the Context Encoder network."""

    encoder_depth: int = 2
    """The depth of the Context Encoder network."""

    encoder_temperature: float = 1.0
    """The temperature of the encoder attention."""

    embedding_dim: int = 50
    """The dimensionality of the context embedding."""

    num_experts: int = 6
    """The number of experts in CARE's task-dependent MoE observation encoder."""
    # 6 for MT10, 10 for MT50


@dataclass(frozen=True, kw_only=True)
class FiLMConfig(NeuralNetworkConfig):
    num_tasks: int
    """The number of tasks (used for extracting the task IDs)."""

    encoder_width: int = 50
    """The width of the Context Encoder network."""

    encoder_depth: int = 2
    """The depth of the Context Encoder network."""

    embedding_dim: int = 50
    """The dimensionality of the context embedding."""


@dataclass(frozen=True, kw_only=True)
class MOOREConfig(NeuralNetworkConfig):
    num_tasks: int
    """The number of tasks (used for extracting the task IDs)."""

    num_experts: int = 4
    """The number of orthogonal experts."""
    # Original values are 4 for MT10 and 6 for MT50


@dataclass(frozen=True, kw_only=True)
class SwitchTransformerBlockConfig(NeuralNetworkConfig):
    # 模块输出维度
    dim: int = 256
    # 每块专家数量
    num_experts: int = 8
    # 多头注意力头数
    num_heads: int = 4
    # 门控网络峰值
    capacity_factor: float = 1.0
    # 前馈网络扩展倍数
    mult: int = 4
    # 是否使用辅助损失
    use_aux_loss: bool = False
    # 是否启用causal
    causal: bool = True
    dropout_rate: float = 0.05
    layer_norm_exp: bool = False

@dataclass(frozen=True, kw_only=True)
class BRMoEBlockConfig(NeuralNetworkConfig):
    dim: int = 256
    num_experts: int = 16
    num_task_routers: int = 50
    num_heads: int = 4
    top_m_routers: int = 2
    top_k_experts: int = 3
    expert_hidden_dim: int = 64
    shared_hidden_dim: int = 256
    router_hidden_dim: int | None = None
    mult: int = 4
    causal: bool = True
    dropout_rate: float = 0.05
    use_aux_loss: bool = True
    use_shared_expert: bool = True
    force_current_router_train: bool = True
    normalize_router_outputs: bool = False

@dataclass(frozen=True, kw_only=True)
class SwitchTransformerBlockConfig2(NeuralNetworkConfig):
    # 模块输出维度
    dim: int = 256
    # 每块专家数量
    num_experts: int = 8
    # 多头注意力头数
    num_heads: int = 4
    # 门控网络峰值
    capacity_factor: float = 1.0
    # 前馈网络扩展倍数
    mult: int = 4
    # 是否使用辅助损失
    use_aux_loss: bool = False
    # 是否启用causal
    causal: bool = True
    dropout_rate: float = 0.05
    layer_norm_exp: bool = False

@dataclass(frozen=True, kw_only=True)
class CBPSwitchTransformerBlockConfig(NeuralNetworkConfig):
    # 模块输出维度
    dim: int = 128
    # 每块专家数量
    num_experts: int = 8
    # 多头注意力头数
    num_heads: int = 4
    # 门控网络峰值
    capacity_factor: float = 1.0
    # 前馈网络扩展倍数
    mult: int = 8
    # 是否使用辅助损失
    use_aux_loss: bool = False
    # 是否启用causal
    causal: bool = True
    dropout_rate: float = 0.05

@dataclass(frozen=True, kw_only=True)
class WrapperSwitchTransformerConfig(NeuralNetworkConfig):
    block_depth: int = 3
    hidden_dim: int = 128


@dataclass(frozen=True, kw_only=True)
class TransformerMoEConfig:
    """Configuration for TransformerMoE model"""
    dim: int
    heads: int
    dim_head: int = 64
    mult: int = 4
    num_experts: int = 3
    depth: int = 4
    capacity_factor: float = 1.0
    epsilon: float = 1e-6
    dropout_rate: float = 0.1
    use_aux_loss: bool = False
    aux_loss_weight: float = 0.01


@dataclass(frozen=True, kw_only=True)
class DT_BlockConfig(NeuralNetworkConfig):
    """Configuration for DT Block"""
    h_dim: int = 128
    max_T: int = 20
    n_heads: int = 4
    drop_p: float = 0.1
    dtype: Any = jnp.float32
    deterministic: bool = False if drop_p > 0.0 else True
    kernel_init: Callable[..., Any] = lecun_normal()
    bias_init: Callable[..., Any] = zeros



@dataclass(frozen=True, kw_only=True)
class NoiseBlockMoEConfig(NeuralNetworkConfig):
    """Heads' quantity of Attention, must be divisible by x.shape[-1]"""
    n_heads: int = 4
    """Experts' quantity in MoE layer"""
    num_experts: int = 4
    """Router choices of top_k experts"""
    top_k: int = 2
    """ Whether to use shared expert across layers """
    use_shared_expert: bool = False
    """ Whether to use conditional router, default False for distillation """
    cond_router: bool = False
    """ Whether to use auxiliary loss from MoE router """
    use_aux_loss: bool = True
