import enum
import sys

import flax.linen
import jax
import optax

# Python <3.11 compatibility: enum.member is unavailable
if sys.version_info >= (3, 11):
    _member = enum.member
else:
    class _member:
        """Wrap a callable so Enum treats it as a member value, not a descriptor."""
        __slots__ = ('_fn',)
        def __init__(self, fn):
            self._fn = fn
        def __call__(self, *args, **kwargs):
            return self._fn(*args, **kwargs)


def _uniform_init(bound: float) -> jax.nn.initializers.Initializer:
    import metaworld_algorithms.nn.initializers

    return metaworld_algorithms.nn.initializers.uniform(bound)


class Initializer(enum.Enum):
    ZEROS = _member(lambda: jax.nn.initializers.zeros)  # noqa: E731
    HE_NORMAL = _member(jax.nn.initializers.he_normal)
    HE_UNIFORM = _member(jax.nn.initializers.he_uniform)
    XAVIER_NORMAL = _member(jax.nn.initializers.xavier_normal)
    XAVIER_UNIFORM = _member(jax.nn.initializers.xavier_uniform)
    CONSTANT = _member(jax.nn.initializers.constant)
    UNIFORM = _member(_uniform_init)
    ORTHOGONAL = _member(jax.nn.initializers.orthogonal)

    def __call__(self, *args, **kwargs):
        return self.value(*args, **kwargs)


class Activation(enum.Enum):
    ReLU = _member(jax.nn.relu)
    Tanh = _member(jax.nn.tanh)
    LeakyReLU = _member(jax.nn.leaky_relu)
    PReLU = _member(lambda x: flax.linen.PReLU()(x))  # noqa: E731
    ReLU6 = _member(jax.nn.relu6)
    SiLU = _member(jax.nn.silu)
    GELU = _member(jax.nn.gelu)
    GLU = _member(jax.nn.glu)
    Identity = _member(lambda x: x)

    def __call__(self, *args, **kwargs):
        return self.value(*args, **kwargs)


class Optimizer(enum.Enum):
    Adam = _member(optax.adam)
    AdamW = _member(optax.adamw)
    RMSProp = _member(optax.rmsprop)
    SGD = _member(optax.sgd)

    def __call__(self, learning_rate: float, **kwargs):
        return self.value(learning_rate, **kwargs)


class StdType(enum.Enum):
    MLP_HEAD = enum.auto()
    PARAM = enum.auto()


class CellType(enum.Enum):
    RNN = _member(flax.linen.RNNCellBase)
    LSTM = _member(flax.linen.OptimizedLSTMCell)
    GRU = _member(flax.linen.GRUCell)

    def __call__(self, *args, **kwargs):
        return self.value(*args, **kwargs)
