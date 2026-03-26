"""Entry script for RoboTwin multi-task Behavioral Cloning."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")

from dataclasses import dataclass
from pathlib import Path

import tyro

from robotwin.config import RoboTwinDataConfig, ROBOTWIN_TASKS
from robotwin.train_bc import BCTrainConfig, train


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
    num_epochs: int = 50
    eval_every: int = 5
    # output
    ckpt_dir: Path = Path("./robotwin_ckpts")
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

    cfg = BCTrainConfig(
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
        num_epochs=args.num_epochs,
        eval_every=args.eval_every,
        seed=args.seed,
        ckpt_dir=args.ckpt_dir,
        cache_dir=args.cache_dir,
    )

    train(cfg)


if __name__ == "__main__":
    main()
