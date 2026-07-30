from dataclasses import dataclass

from metaworld_algorithms.config.utils import Initializer, StdType
import flax.linen as nn

from .nn import (
    NeuralNetworkConfig,
    RecurrentNeuralNetworkConfig,
    VanillaNetworkConfig,
    TransformerMoEConfig,
    SwitchTransformerBlockConfig,
    BRMoEBlockConfig,
    NoiseBlockMoEConfig,
)
import jax.numpy as jnp
from flax.linen.initializers import lecun_normal, zeros

from typing import Any, Callable, Optional



@dataclass(frozen=True)
class ContinuousActionPolicyConfig:
    network_config: NeuralNetworkConfig = VanillaNetworkConfig(width=400, depth=3)
    """The config for the neural network to use for function approximation."""

    squash_tanh: bool = True
    """Whether or not to squash the outputs with tanh."""

    log_std_min: float | None = -20.0
    """The minimum possible log standard deviation for each action distribution."""

    log_std_max: float | None = 2.0
    """The maximum possible log standard deviation for each action distribution."""

    std_type: StdType = StdType.MLP_HEAD
    """How to learn the standard deviation of the distribution.
    `MLP_HEAD` means it will be an output head from the last layer of the MLP torso and therefore state-dependent.
    `PARAM` means it will be a learned parameter per action dimension that will be state-independent."""

    head_kernel_init: Initializer | None = None
    """Override the initializer to use for the MLP head weights."""

    head_bias_init: Initializer | None = None
    """Override the initializer to use for the MLP head biases."""


@dataclass(frozen=True)
class RecurrentContinuousActionPolicyConfig:
    network_config: RecurrentNeuralNetworkConfig = RecurrentNeuralNetworkConfig()
    """The config for the neural network to use for function approximation."""

    encoder_config: NeuralNetworkConfig | None = VanillaNetworkConfig(
        width=400, depth=2
    )
    """The config for the neural network to use for encoding the observations. The optimizer config for this network is ignored."""

    squash_tanh: bool = True
    """Whether or not to squash the outputs with tanh."""

    log_std_min: float | None = -20.0
    """The minimum possible log standard deviation for each action distribution."""

    log_std_max: float | None = 2.0
    """The maximum possible log standard deviation for each action distribution."""

    std_type: StdType = StdType.MLP_HEAD
    """How to learn the standard deviation of the distribution.
    `MLP_HEAD` means it will be an output head from the last layer of the MLP torso and therefore state-dependent.
    `PARAM` means it will be a learned parameter per action dimension that will be state-independent."""

    head_kernel_init: Initializer | None = None
    """Override the initializer to use for the MLP head weights."""

    head_bias_init: Initializer | None = None
    """Override the initializer to use for the MLP head biases."""

    activate_head: bool = False
    """Whether or not to activate the MLP head after the RNN layer."""


@dataclass(frozen=True)
class QValueFunctionConfig:
    network_config: NeuralNetworkConfig = VanillaNetworkConfig(width=400, depth=3)
    """The config for the neural network to use for function approximation."""

    use_classification: bool = False
    """Whether or not to use classification instead of regression."""


@dataclass(frozen=True)
class ValueFunctionConfig(QValueFunctionConfig): ...

@dataclass(frozen=True)
class DistillTransformerPolicyConfig():
    use_aux_loss: bool = False
    block_depth: int = 3  # switch transformer blocks 堆叠数量
    
    network_config: SwitchTransformerBlockConfig = SwitchTransformerBlockConfig()

    kernel_init: Initializer | None = Initializer.HE_UNIFORM
    bias_init: Initializer | None = Initializer.ZEROS

    log_std_min: float | None = -2.0
    """The minimum possible log standard deviation for each action distribution."""

    log_std_max: float | None = 2.0
    """The maximum possible log standard deviation for each action distribution."""
    use_tanh : bool = False


@dataclass(frozen=True)
class SeqTransformerPolicyConfig():
    block_depth: int = 3  # switch transformer blocks 堆叠数量
    
    network_config: SwitchTransformerBlockConfig = SwitchTransformerBlockConfig()

    kernel_init: Initializer | None = Initializer.HE_UNIFORM
    bias_init: Initializer | None = Initializer.ZEROS

    log_std_min: float | None = -20.0
    """The minimum possible log standard deviation for each action distribution."""

    log_std_max: float | None = 2.0
    """The maximum possible log standard deviation for each action distribution."""
    use_tanh : bool = False


@dataclass(frozen=True)
class SeqMLPPolicyConfig():
    network_config: VanillaNetworkConfig = VanillaNetworkConfig(width=256, depth=6)

    kernel_init: Initializer | None = Initializer.HE_UNIFORM
    bias_init: Initializer | None = Initializer.ZEROS

    log_std_min: float | None = -20.0
    """The minimum possible log standard deviation for each action distribution."""

    log_std_max: float | None = 2.0
    """The maximum possible log standard deviation for each action distribution."""
    use_tanh: bool = False


@dataclass(frozen=True)
class BRMoEPolicyConfig():
    block_depth: int = 1

    network_config: BRMoEBlockConfig = BRMoEBlockConfig()

    kernel_init: Initializer | None = Initializer.HE_UNIFORM
    bias_init: Initializer | None = Initializer.ZEROS

    log_std_min: float | None = -20.0
    """The minimum possible log standard deviation for each action distribution."""

    log_std_max: float | None = 2.0
    """The maximum possible log standard deviation for each action distribution."""

    use_tanh: bool = False


@dataclass(frozen=True)
class ContextTransformerConfig():
    
    # 模块输出维度
    h_dim: int = 128
    context_len: int = 20
    n_heads: int = 4
    block_depth: int = 3  # switch transformer blocks 堆叠数量
    network_config: SwitchTransformerBlockConfig = SwitchTransformerBlockConfig()
    use_action_tanh: bool = False

    block_depth: int = 3  # switch transformer blocks 堆叠数量
    
    network_config: SwitchTransformerBlockConfig = SwitchTransformerBlockConfig()

    kernel_init: Initializer | None = Initializer.HE_UNIFORM
    bias_init: Initializer | None = Initializer.ZEROS

    log_std_min: float | None = -20.0
    """The minimum possible log standard deviation for each action distribution."""

    log_std_max: float | None = 2.0
    """The maximum possible log standard deviation for each action distribution."""
    use_tanh : bool = False
    prompt_num: int = 5

@dataclass(frozen=True)
class DecisionTransformerConfig():
    
    # 模块输出维度
    h_dim: int = 128
    context_len: int = 20
    n_heads: int = 4
    drop_p: float = 0.1
    dtype: Any = jnp.float32
    max_timestep: int = 4096
    resid_pdrop: float = 0.1
    name: str = None
    kernel_init: Callable[..., Any] = lecun_normal()
    bias_init: Callable[..., Any] = zeros
    block_depth: int = 3  # switch transformer blocks 堆叠数量
    network_config: SwitchTransformerBlockConfig = SwitchTransformerBlockConfig()
    use_action_tanh: bool = False

@dataclass(frozen=True)
class SeqMOOREPolicyConfig():
    network_config: SwitchTransformerBlockConfig = SwitchTransformerBlockConfig()

    kernel_init: Initializer | None = Initializer.HE_UNIFORM
    bias_init: Initializer | None = Initializer.ZEROS

    std_type: StdType = StdType.MLP_HEAD

    log_std_min: float | None = -20.0
    """The minimum possible log standard deviation for each action distribution."""

    log_std_max: float | None = 2.0
    """The maximum possible log standard deviation for each action distribution."""
    use_tanh: bool = False

    use_te: bool = True

    block_depth: int = 3


@dataclass(frozen=True)
class TaskEmbedderConfig():
    embedding_dim: int = 16
    hidden_dim: int = 128
    block_depth: int = 3  # switch transformer blocks 堆叠数量
    seq_len: int = 1500
    network_config: SwitchTransformerBlockConfig = SwitchTransformerBlockConfig()
