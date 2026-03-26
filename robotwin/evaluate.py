"""
Evaluate a trained SeqTransformerPolicy on RoboTwin validation data.

Reports per-task MSE between predicted and ground-truth actions.
"""
from __future__ import annotations

import pathlib
from typing import Dict, List, Optional

import jax
import jax.numpy as jnp
import numpy as np

from .config import RoboTwinDataConfig, ROBOTWIN_TASKS
from .data_loader import (
    build_multitask_dataset,
    make_sequence_dataset,
    train_val_split,
)
from .train_bc import BCTrainConfig, build_policy, load_ckpt
from .vision_encoder import init_vision_encoder, precompute_image_features


def evaluate(
    cfg: BCTrainConfig,
    ckpt_path: Optional[pathlib.Path] = None,
    tasks: Optional[List[str]] = None,
    num_episodes_per_task: int = 50,
) -> Dict[str, float]:
    """Compute per-task and overall action MSE on the validation split.

    Returns dict mapping task_name → mse, plus 'mean' for the average.
    """
    tasks = tasks or cfg.data_cfg.tasks
    np.random.seed(cfg.seed)

    # Vision encoder
    compute_img_fn = None
    if cfg.data_cfg.use_images:
        _, enc_params = init_vision_encoder(
            image_size=cfg.data_cfg.image_size,
            num_cameras=len(cfg.data_cfg.cameras),
            per_cam_feat=cfg.per_cam_feat,
            seed=cfg.seed,
        )

        def compute_img_fn(images):
            return precompute_image_features(
                images, enc_params,
                per_cam_feat=cfg.per_cam_feat,
                num_cameras=len(cfg.data_cfg.cameras),
            )

    # Build dataset (full) → keep only validation
    flat_ds = build_multitask_dataset(
        cfg.data_cfg, tasks=tasks, compute_image_features_fn=compute_img_fn,
    )
    seq_ds = make_sequence_dataset(flat_ds, cfg.seq_len)
    _, val_ds = train_val_split(seq_ds, val_ratio=cfg.data_cfg.val_ratio, seed=cfg.seed)

    # Build model & load checkpoint
    _, state = build_policy(cfg)
    if ckpt_path is None:
        ckpt_path = cfg.ckpt_dir / "best"
    state = load_ckpt(state, ckpt_path)

    # Evaluate per-task
    val_obs = jnp.array(val_ds["observations"])
    val_act = jnp.array(val_ds["actions"])
    val_tid = np.array(val_ds["task_id"])

    dist, _ = state.apply_fn(state.params, val_obs, deterministic=True)
    pred = np.array(dist.mode())
    target = np.array(val_act[:, -1, :])

    results: Dict[str, float] = {}
    for tid, task_name in enumerate(tasks):
        mask = val_tid == tid
        if mask.sum() == 0:
            results[task_name] = float("nan")
            continue
        mse = float(np.mean((pred[mask] - target[mask]) ** 2))
        results[task_name] = mse

    results["mean"] = float(np.mean(list(v for v in results.values() if not np.isnan(v))))

    # Pretty print
    print("\n" + "=" * 50)
    print("Per-task action MSE (validation)")
    print("=" * 50)
    for task_name in tasks:
        mse = results.get(task_name, float("nan"))
        bar = "█" * int(min(mse * 1000, 40))
        print(f"  {task_name:30s}  {mse:.6f}  {bar}")
    print("-" * 50)
    print(f"  {'MEAN':30s}  {results['mean']:.6f}")
    print("=" * 50)

    return results
