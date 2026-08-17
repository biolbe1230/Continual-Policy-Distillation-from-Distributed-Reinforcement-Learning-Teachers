from .continual_world_v1 import ContinualWorldV1Config

try:
    from .metaworld import MetaworldConfig, MetaworldMetaLearningConfig
except Exception:
    # Strict Continual World v1 uses the old MetaWorld package, which may not
    # expose the Gymnasium evaluation helpers required by the v3 wrapper.
    MetaworldConfig = None
    MetaworldMetaLearningConfig = None

__all__ = [
    "ContinualWorldV1Config",
    "MetaworldConfig",
    "MetaworldMetaLearningConfig",
]
