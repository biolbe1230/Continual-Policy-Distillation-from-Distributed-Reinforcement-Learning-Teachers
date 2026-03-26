"""Entry script for RoboTwin 3-stage Continual Learning."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")

from dataclasses import dataclass
from pathlib import Path

import tyro

from robotwin.config import RoboTwinDataConfig, CL_STAGES, ROBOTWIN_TASKS
from robotwin.train_bc import BCTrainConfig
from robotwin.train_cl import CLTrainConfig, train_cl


@dataclass(frozen=True)
class Args:
    seed: int = 42
    # data
    data_root: Path = Path("/data/datasets/liyuxuan/Robotwin/Robotwin_CL")
    use_images: bool = True
    seq_len: int = 20
    max_episodes_per_task: int | None = None
    # model
    hidden_size: int = 256
    block_depth: int = 5
    num_experts: int = 8
    num_heads: int = 4
    multi_token: bool = False
    # training
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 128
    epochs_per_round: int = 5
    rounds_per_stage: int = 8
    # CL-specific
    experts_to_add: int = 1
    use_replay: bool = True
    replay_ratio: float = 0.3
    max_replay_per_task: int = 500
    freeze_gate_after_round: int = 1
    # output
    ckpt_dir: Path = Path("./robotwin_cl_ckpts")
    cache_dir: Path = Path("/data/datasets/liyuxuan/Robotwin/Robotwin_Data")


def main() -> None:
    args = tyro.cli(Args)

    data_cfg = RoboTwinDataConfig(
        data_root=args.data_root,
        tasks=ROBOTWIN_TASKS,
        seq_len=args.seq_len,
        use_images=args.use_images,
        max_episodes_per_task=args.max_episodes_per_task,
        seed=args.seed,
    )

    bc_cfg = BCTrainConfig(
        data_cfg=data_cfg,
        hidden_size=args.hidden_size,
        seq_len=args.seq_len,
        block_depth=args.block_depth,
        num_experts=args.num_experts,
        num_heads=args.num_heads,
        multi_token=args.multi_token,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        seed=args.seed,
        ckpt_dir=args.ckpt_dir,
        cache_dir=args.cache_dir,
    )

    cl_cfg = CLTrainConfig(
        bc_cfg=bc_cfg,
        stages=CL_STAGES,
        experts_to_add_per_stage=args.experts_to_add,
        rounds_per_stage=args.rounds_per_stage,
        epochs_per_round=args.epochs_per_round,
        use_replay=args.use_replay,
        replay_ratio=args.replay_ratio,
        max_replay_per_task=args.max_replay_per_task,
        freeze_gate_after_round=args.freeze_gate_after_round,
        ckpt_dir=args.ckpt_dir,
        seed=args.seed,
    )

    train_cl(cl_cfg)


if __name__ == "__main__":
    main()
