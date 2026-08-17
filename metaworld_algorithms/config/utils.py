import enum

import flax.linen
import jax
import optax


class _CallableEnumValue:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


def _enum_member(value):
    if hasattr(enum, "member"):
        return enum.member(value)
    return _CallableEnumValue(value)


def _uniform_init(bound: float) -> jax.nn.initializers.Initializer:
    import metaworld_algorithms.nn.initializers

    return metaworld_algorithms.nn.initializers.uniform(bound)


class Initializer(enum.Enum):
    ZEROS = _enum_member(lambda: jax.nn.initializers.zeros)  # noqa: E731
    HE_NORMAL = _enum_member(jax.nn.initializers.he_normal)
    HE_UNIFORM = _enum_member(jax.nn.initializers.he_uniform)
    XAVIER_NORMAL = _enum_member(jax.nn.initializers.xavier_normal)
    XAVIER_UNIFORM = _enum_member(jax.nn.initializers.xavier_uniform)
    CONSTANT = _enum_member(jax.nn.initializers.constant)
    UNIFORM = _enum_member(_uniform_init)
    ORTHOGONAL = _enum_member(jax.nn.initializers.orthogonal)

    def __call__(self, *args, **kwargs):
        return self.value(*args, **kwargs)


class Activation(enum.Enum):
    ReLU = _enum_member(jax.nn.relu)
    Tanh = _enum_member(jax.nn.tanh)
    LeakyReLU = _enum_member(jax.nn.leaky_relu)
    PReLU = _enum_member(lambda x: flax.linen.PReLU()(x))  # noqa: E731
    ReLU6 = _enum_member(jax.nn.relu6)
    SiLU = _enum_member(jax.nn.silu)
    GELU = _enum_member(jax.nn.gelu)
    GLU = _enum_member(jax.nn.glu)
    Identity = _enum_member(lambda x: x)

    def __call__(self, *args, **kwargs):
        return self.value(*args, **kwargs)


class Optimizer(enum.Enum):
    Adam = _enum_member(optax.adam)
    AdamW = _enum_member(optax.adamw)
    RMSProp = _enum_member(optax.rmsprop)
    SGD = _enum_member(optax.sgd)

    def __call__(self, learning_rate: float, **kwargs):
        return self.value(learning_rate, **kwargs)


class StdType(enum.Enum):
    MLP_HEAD = enum.auto()
    PARAM = enum.auto()


class CellType(enum.Enum):
    RNN = _enum_member(flax.linen.RNNCellBase)
    LSTM = _enum_member(flax.linen.OptimizedLSTMCell)
    GRU = _enum_member(flax.linen.GRUCell)

    def __call__(self, *args, **kwargs):
        return self.value(*args, **kwargs)
