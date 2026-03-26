"""
Multi-task Behavioral Cloning (BC) trainer for RoboTwin.

Uses the existing SeqTransformerPolicy (Switch-Transformer MoE backbone)
from metaworld_algorithms.  The training loop mirrors the Sequpdate method
in DTKW but is simplified to pure offline BC.
"""
from __future__ import annotations

import time
import pathlib
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState

from .policy import SeqTransformerPolicyConfig, SwitchTransformerBlockConfig, SeqTransformerPolicy

from .config import RoboTwinDataConfig, ACTION_DIM, PROPRIO_DIM
from .data_loader import (
    build_multitask_dataset,
    compute_valid_starts,
    build_batch_from_starts,
)
from .vision_encoder import (
    MultiCamEncoder,
    init_vision_encoder,
    precompute_image_features,
)


# ─────────────── Configuration ───────────────

@dataclass
class BCTrainConfig:
    """Hyper-parameters for multi-task BC training."""
    # data
    data_cfg: RoboTwinDataConfig = field(default_factory=RoboTwinDataConfig)
    # model
    hidden_size: int = 256
    seq_len: int = 20
    block_depth: int = 5
    num_experts: int = 8
    num_heads: int = 4
    moe_dim: int = 256
    use_aux_loss: bool = True
    use_tanh: bool = False
    per_cam_feat: int = 64       # per-camera CNN feature dim
    multi_token: bool = False    # split obs into separate proprio / cam tokens
    # training
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 128
    num_epochs: int = 50
    eval_every: int = 5
    aux_loss_coef: float = 0.0001
    seed: int = 42
    # checkpoint
    ckpt_dir: pathlib.Path = pathlib.Path("./robotwin_ckpts")
    # preprocessed data cache
    cache_dir: pathlib.Path | None = pathlib.Path("/data/datasets/liyuxuan/Robotwin/Robotwin_Data")

    @property
    def obs_dim(self) -> int:
        """Observation dim fed to SeqTransformerPolicy."""
        img_feat = len(self.data_cfg.cameras) * self.per_cam_feat if self.data_cfg.use_images else 0
        return PROPRIO_DIM + img_feat


# ─────────────── Model initialisation ───────────────

def build_policy(cfg: BCTrainConfig) -> Tuple[SeqTransformerPolicy, TrainState]:
    """Create SeqTransformerPolicy + optimizer TrainState."""
    policy_config = SeqTransformerPolicyConfig(
        network_config=SwitchTransformerBlockConfig(
            dim=cfg.moe_dim,
            use_aux_loss=cfg.use_aux_loss,
            num_experts=cfg.num_experts,
            num_heads=cfg.num_heads,
            causal=True,
            mult=4,
            layer_norm_exp=False,
        ),
        block_depth=cfg.block_depth,
        use_tanh=cfg.use_tanh,
        multi_token=cfg.multi_token,
        proprio_dim=PROPRIO_DIM,
        per_cam_feat=cfg.per_cam_feat,
        num_cameras=len(cfg.data_cfg.cameras),
    )

    net = SeqTransformerPolicy(
        action_dim=ACTION_DIM,
        config=policy_config,
        hidden_dim=cfg.hidden_size,
        seq_len=cfg.seq_len,
    )

    rng = jax.random.PRNGKey(cfg.seed)
    dummy_obs = jnp.zeros((1, cfg.seq_len, cfg.obs_dim), dtype=jnp.float32)
    params = net.init(rng, dummy_obs)

    tx = optax.adamw(learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay)
    state = TrainState.create(apply_fn=net.apply, params=params, tx=tx)
    return net, state


# ─────────────── Train / eval steps ───────────────

@jax.jit
def _train_step(state: TrainState, batch_obs, batch_act, aux_loss_coef, dropout_key):
    """One gradient step of BC + MoE aux loss."""

    def loss_fn(params):
        rngs = {"dropout": dropout_key}
        dist, aux_info = state.apply_fn(params, batch_obs, deterministic=False, rngs=rngs)
        # MSE on last-step action prediction  (policy predicts from last seq position)
        pred_mean = dist.mode()                # (B, action_dim)
        target = batch_act[:, -1, :]           # (B, action_dim)
        mse = jnp.mean((pred_mean - target) ** 2)
        aux = aux_info.get("aux_loss", 0.0)
        total = mse + aux_loss_coef * aux
        return total, {"mse": mse, "aux": aux}

    (loss, info), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss, info


@jax.jit
def _eval_step(state: TrainState, batch_obs, batch_act):
    """Compute action MSE on a single batch (no grad)."""
    dist, _ = state.apply_fn(state.params, batch_obs, deterministic=True)
    pred = dist.mode()
    target = batch_act[:, -1, :]
    se = jnp.sum((pred - target) ** 2)
    count = pred.shape[0] * pred.shape[1]
    return se, count


def eval_on_starts(
    state: TrainState,
    obs: np.ndarray,
    act: np.ndarray,
    val_starts: np.ndarray,
    seq_len: int,
    batch_size: int = 256,
) -> float:
    """Evaluate MSE over validation valid_starts in batches (on-the-fly windowing)."""
    total_se, total_n = 0.0, 0
    for i in range(0, len(val_starts), batch_size):
        starts = val_starts[i : i + batch_size]
        b_obs, b_act = build_batch_from_starts(obs, act, starts, seq_len)
        se, count = _eval_step(state, jnp.array(b_obs), jnp.array(b_act))
        total_se += float(se)
        total_n += int(count)
    return total_se / max(total_n, 1)


# ─────────────── Main training loop ───────────────

def train(cfg: BCTrainConfig):
    """Full multi-task BC training pipeline (Sequpdate style)."""
    print("=" * 60)
    print("RoboTwin Multi-Task Behavioral Cloning")
    print("=" * 60)

    rng = jax.random.PRNGKey(cfg.seed)
    np.random.seed(cfg.seed)

    # ── 1. Vision encoder (if images used) ──
    compute_img_fn = None
    if cfg.data_cfg.use_images:
        print("[Vision] Initialising CNN encoder …")
        _enc, enc_params = init_vision_encoder(
            image_size=cfg.data_cfg.image_size,
            num_cameras=len(cfg.data_cfg.cameras),
            per_cam_feat=cfg.per_cam_feat,
            seed=cfg.seed,
        )

        def compute_img_fn(images: np.ndarray) -> np.ndarray:
            return precompute_image_features(
                images, enc_params,
                per_cam_feat=cfg.per_cam_feat,
                num_cameras=len(cfg.data_cfg.cameras),
            )

    # ── 2. Load flat data ──
    print("[Data] Building multi-task dataset …")
    if cfg.cache_dir:
        print(f"  Cache dir: {cfg.cache_dir}")
    flat_ds = build_multitask_dataset(cfg.data_cfg, compute_image_features_fn=compute_img_fn,
                                      cache_dir=cfg.cache_dir)
    obs = flat_ds["observations"]    # (N, obs_dim)  numpy
    act = flat_ds["actions"]         # (N, act_dim)  numpy
    dones = flat_ds["dones"]         # (N,)
    print(f"  Total flat samples: {obs.shape[0]}")

    # ── 3. Compute valid starts (Sequpdate style – no pre-materialised windows) ──
    print(f"[Data] Computing valid starts (seq_len={cfg.seq_len}) …")
    valid_starts = compute_valid_starts(dones, cfg.seq_len)
    print(f"  Valid windows: {len(valid_starts)}")

    # ── Train / val split on starts ──
    rng_split = np.random.RandomState(cfg.seed)
    perm = rng_split.permutation(len(valid_starts))
    n_val = max(1, int(len(valid_starts) * cfg.data_cfg.val_ratio))
    val_starts = valid_starts[perm[:n_val]]
    train_starts = valid_starts[perm[n_val:]]
    print(f"  Train: {len(train_starts)}  Val: {len(val_starts)}")

    # ── 4. Build policy ──
    print("[Model] Building SeqTransformerPolicy …")
    net, state = build_policy(cfg)
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
    print(f"  Parameters: {n_params:,}")

    # ── 5. Training loop (on-the-fly windowing, data stays on CPU) ──
    n_train = len(train_starts)
    steps_per_epoch = max(1, n_train // cfg.batch_size)

    cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_mse = float("inf")
    dropout_key = jax.random.PRNGKey(cfg.seed + 1)

    for epoch in range(1, cfg.num_epochs + 1):
        t0 = time.time()
        shuffled_idx = np.random.permutation(n_train)
        epoch_loss, epoch_mse, epoch_aux = 0.0, 0.0, 0.0

        for step in range(steps_per_epoch):
            idx = shuffled_idx[step * cfg.batch_size : (step + 1) * cfg.batch_size]
            if len(idx) == 0:
                continue
            starts = train_starts[idx]

            # On-the-fly windowing (mirrors Sequpdate's np.stack pattern)
            batch_obs, batch_act = build_batch_from_starts(obs, act, starts, cfg.seq_len)

            dropout_key, dk = jax.random.split(dropout_key)
            state, loss, info = _train_step(
                state,
                jnp.array(batch_obs),
                jnp.array(batch_act),
                cfg.aux_loss_coef,
                dk,
            )
            epoch_loss += float(loss)
            epoch_mse += float(info["mse"])
            epoch_aux += float(info["aux"])

        epoch_loss /= steps_per_epoch
        epoch_mse /= steps_per_epoch
        epoch_aux /= steps_per_epoch
        dt = time.time() - t0

        # ── Evaluate ──
        if epoch % cfg.eval_every == 0 or epoch == 1:
            val_mse = eval_on_starts(state, obs, act, val_starts, cfg.seq_len, cfg.batch_size)
            marker = ""
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                _save_ckpt(state, cfg.ckpt_dir / "best")
                marker = " ★"
            print(
                f"Epoch {epoch:3d}/{cfg.num_epochs}  "
                f"loss={epoch_loss:.5f} mse={epoch_mse:.5f} aux={epoch_aux:.5f}  "
                f"val_mse={val_mse:.5f}{marker}  "
                f"({dt:.1f}s)"
            )
        else:
            print(
                f"Epoch {epoch:3d}/{cfg.num_epochs}  "
                f"loss={epoch_loss:.5f} mse={epoch_mse:.5f} aux={epoch_aux:.5f}  "
                f"({dt:.1f}s)"
            )

    # ── 6. Save final ──
    _save_ckpt(state, cfg.ckpt_dir / "final")
    print(f"\n✓ Training done.  Best val MSE = {best_val_mse:.6f}")
    print(f"  Checkpoints in {cfg.ckpt_dir}")
    return state


# ─────────────── Checkpoint helpers ───────────────

def _save_ckpt(state: TrainState, path: pathlib.Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "params.msgpack", "wb") as f:
        f.write(serialization.to_bytes(state.params))


def load_ckpt(state: TrainState, path: pathlib.Path) -> TrainState:
    with open(path / "params.msgpack", "rb") as f:
        params = serialization.from_bytes(state.params, f.read())
    return state.replace(params=params)
