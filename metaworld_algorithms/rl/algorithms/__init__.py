from metaworld_algorithms.config.rl import AlgorithmConfig

from .base import Algorithm, OffPolicyAlgorithm
from .mtsac import MTSAC, MTSACConfig
from .ppo import PPOConfig, PPO
from .rft_ppo import RFTPPOConfig, RFTPPO, RFTPPOStageTrainingConfig
from .gsde_ppo import GsdePPOConfig, GsdePPO
from .sac import SAC, SACConfig
from .mamltrpo import MAMLTRPO, MAMLTRPOConfig
from .rl2 import RL2, RL2Config
from .cpd import CPD, CPDConfig
from .cka_cpd import CKACPD, CKACPDConfig
from .cpd_dagger import (
    CPDDAgger,
    CPDDAggerConfig,
    CPDDAggerTrainingConfig,
    DAggerStageContext,
)
from .worker_ppo import WorkerPPO, WorkerPPOConfig
from .taskembedder import TE, TEConfig

def get_algorithm_for_config(config: AlgorithmConfig) -> type[Algorithm]:
    if type(config) is MTSACConfig:
        return MTSAC
    elif type(config) is PPOConfig:
        return PPO
    elif type(config) is RFTPPOConfig:
        return RFTPPO
    elif type(config) is GsdePPOConfig:
        return GsdePPO
    elif type(config) is SACConfig:
        return SAC
    elif type(config) is MAMLTRPOConfig:
        return MAMLTRPO
    elif type(config) is RL2Config:
        return RL2
    elif type(config) is CPDConfig:
        return CPD
    elif type(config) is CKACPDConfig:
        return CKACPD
    elif type(config) is CPDDAggerConfig:
        return CPDDAgger
    elif type(config) is WorkerPPOConfig:
        return WorkerPPO
    elif type(config) is TEConfig:
        return TE
    else:
        raise ValueError(f"Invalid config type: {type(config)}")


__all__ = [
    "Algorithm",
    "OffPolicyAlgorithm",
    "MTSAC",
    "PPO",
    "RFTPPO",
    "GsdePPO",
    "MTSACConfig",
    "PPOConfig",
    "RFTPPOConfig",
    "RFTPPOStageTrainingConfig",
    "GsdePPOConfig",
    "CPD",
    "CPDConfig",
    "CKACPD",
    "CKACPDConfig",
    "CPDDAgger",
    "CPDDAggerConfig",
    "CPDDAggerTrainingConfig",
    "DAggerStageContext",
    "WorkerPPO",
    "WorkerPPOConfig",
]
