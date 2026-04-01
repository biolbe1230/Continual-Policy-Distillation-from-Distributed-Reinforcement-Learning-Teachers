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
    compute_dataset_stats,
    save_dataset_stats,
)
from .vision_encoder import (
    init_vision_encoder,
    precompute_image_features,
    RESNET_FEAT_DIM,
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
    per_cam_feat: int = RESNET_FEAT_DIM  # per-camera feature dim (ResNet18=512)
    multi_token: bool = False    # split obs into separate proprio / cam tokens
    # training
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 128
    num_epochs: int = 500
    eval_every: int = 5
    aux_loss_coef: float = 0.0001
    obs_noise_std: float = 0.01  # Gaussian noise on obs for BC robustness
    chunk_size: int = 10  # action chunking: predict K future actions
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
        chunk_size=cfg.chunk_size,
    )

    rng = jax.random.PRNGKey(cfg.seed)
    dummy_obs = jnp.zeros((1, cfg.seq_len, cfg.obs_dim), dtype=jnp.float32)
    params = net.init(rng, dummy_obs)

    schedule = optax.cosine_decay_schedule(
        init_value=cfg.learning_rate,
        decay_steps=cfg.num_epochs * 100,  # approximate steps; refined in train()
        alpha=0.01,  # min LR ratio
    )
    tx = optax.adamw(learning_rate=schedule, weight_decay=cfg.weight_decay)
    state = TrainState.create(apply_fn=net.apply, params=params, tx=tx)
    return net, state


# ─────────────── Train / eval steps ───────────────

@jax.jit
def _train_step(state: TrainState, batch_obs, batch_act, aux_loss_coef, dropout_key):
    """One gradient step of BC + MoE aux loss."""

    def loss_fn(params):
        rngs = {"dropout": dropout_key}
        dist, aux_info = state.apply_fn(params, batch_obs, deterministic=False, rngs=rngs)
        # L1 on action chunk prediction
        pred_mean = dist.mode()                # (B, chunk_size * action_dim)
        action_dim = batch_act.shape[-1]
        chunk_size = pred_mean.shape[-1] // action_dim
        pred_chunked = pred_mean.reshape(-1, chunk_size, action_dim)
        target = batch_act                     # (B, chunk_size, action_dim)
        l1 = jnp.mean(jnp.abs(pred_chunked - target))
        aux = aux_info.get("aux_loss", 0.0)
        total = l1 + aux_loss_coef * aux
        return total, {"l1": l1, "aux": aux}

    (loss, info), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss, info


@jax.jit
def _eval_step(state: TrainState, batch_obs, batch_act):
    """Compute action L1 on a single batch (no grad)."""
    dist, _ = state.apply_fn(state.params, batch_obs, deterministic=True)
    pred = dist.mode()
    action_dim = batch_act.shape[-1]
    chunk_size = pred.shape[-1] // action_dim
    pred_chunked = pred.reshape(-1, chunk_size, action_dim)
    target = batch_act
    ae = jnp.sum(jnp.abs(pred_chunked - target))
    count = pred_chunked.size
    return ae, count


def eval_on_starts(
    state: TrainState,
    obs: np.ndarray,
    act: np.ndarray,
    val_starts: np.ndarray,
    seq_len: int,
    chunk_size: int = 1,
    batch_size: int = 256,
) -> float:
    """Evaluate L1 over validation valid_starts in batches (on-the-fly windowing)."""
    total_se, total_n = 0.0, 0
    for i in range(0, len(val_starts), batch_size):
        starts = val_starts[i : i + batch_size]
        b_obs, b_act = build_batch_from_starts(obs, act, starts, seq_len, chunk_size)
        se, count = _eval_step(state, jnp.array(b_obs), jnp.array(b_act))
        total_se += float(se)
        total_n += int(count)
    return total_se / max(total_n, 1)


# ─────────────── Main training loop ───────────────

def train(cfg: BCTrainConfig, resume_from: Optional[pathlib.Path] = None):
    """Full multi-task BC training pipeline (Sequpdate style)."""
    print("=" * 60)
    print("RoboTwin Multi-Task Behavioral Cloning")
    print("=" * 60)

    rng = jax.random.PRNGKey(cfg.seed)
    np.random.seed(cfg.seed)

    # ── 1. Vision encoder (if images used) ──
    compute_img_fn = None
    if cfg.data_cfg.use_images:
        _torch_device = 'cuda' if jax.default_backend() == 'gpu' else 'cpu'
        encoder = init_vision_encoder(
            num_cameras=len(cfg.data_cfg.cameras),
            device=_torch_device,
        )

        def compute_img_fn(images: np.ndarray) -> np.ndarray:
            return precompute_image_features(images, encoder)

    # ── 2. Load flat data ──
    print("[Data] Building multi-task dataset …")
    if cfg.cache_dir:
        print(f"  Cache dir: {cfg.cache_dir}")
    flat_ds = build_multitask_dataset(cfg.data_cfg, compute_image_features_fn=compute_img_fn,
                                      cache_dir=cfg.cache_dir)
    obs_raw = flat_ds["observations"]    # (N, obs_dim)  numpy
    act_raw = flat_ds["actions"]         # (N, act_dim)  numpy
    dones = flat_ds["dones"]             # (N,)
    print(f"  Total flat samples: {obs_raw.shape[0]}")

    # ── Compute and save z-score normalization stats ──
    print("[Norm] Computing dataset statistics ...")
    stats = compute_dataset_stats(obs_raw, act_raw)
    stats_path = cfg.ckpt_dir / "dataset_stats.npz"
    save_dataset_stats(stats, stats_path)
    print(f"  Saved to {stats_path}")
    print(f"  obs_mean[:5]: {stats['obs_mean'][:5]}  obs_std[:5]: {stats['obs_std'][:5]}")
    print(f"  act_mean[:5]: {stats['act_mean'][:5]}  act_std[:5]: {stats['act_std'][:5]}")

    # ── Apply z-score normalization ──
    obs = ((obs_raw - stats["obs_mean"]) / stats["obs_std"]).astype(np.float32)
    act = ((act_raw - stats["act_mean"]) / stats["act_std"]).astype(np.float32)
    print(f"  Normalized obs range: [{obs.min():.2f}, {obs.max():.2f}]")
    print(f"  Normalized act range: [{act.min():.2f}, {act.max():.2f}]")

    # ── 3. Compute valid starts (Sequpdate style – no pre-materialised windows) ──
    print(f"[Data] Computing valid starts (seq_len={cfg.seq_len}) …")
    valid_starts = compute_valid_starts(dones, cfg.seq_len, cfg.chunk_size)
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

    # ── Resume from pretrained checkpoint (continual learning) ──
    if resume_from is not None:
        ckpt_file = resume_from / "params.msgpack"
        if ckpt_file.exists():
            state = load_ckpt(state, resume_from)
            print(f"  ★ Resumed params from {resume_from}")
        else:
            print(f"  [WARN] {ckpt_file} not found, training from scratch")

    # ── 5. Training loop (on-the-fly windowing, data stays on CPU) ──
    n_train = len(train_starts)
    steps_per_epoch = max(1, n_train // cfg.batch_size)

    cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_mse = float("inf")
    dropout_key = jax.random.PRNGKey(cfg.seed + 1)

    for epoch in range(1, cfg.num_epochs + 1):
        t0 = time.time()
        shuffled_idx = np.random.permutation(n_train)
        epoch_loss, epoch_l1, epoch_aux = 0.0, 0.0, 0.0

        for step in range(steps_per_epoch):
            idx = shuffled_idx[step * cfg.batch_size : (step + 1) * cfg.batch_size]
            if len(idx) == 0:
                continue
            starts = train_starts[idx]

            # On-the-fly windowing (mirrors Sequpdate's np.stack pattern)
            batch_obs, batch_act = build_batch_from_starts(obs, act, starts, cfg.seq_len)

            # Observation noise augmentation for BC robustness
            if cfg.obs_noise_std > 0:
                batch_obs = batch_obs + np.random.randn(*batch_obs.shape).astype(np.float32) * cfg.obs_noise_std

            dropout_key, dk = jax.random.split(dropout_key)
            state, loss, info = _train_step(
                state,
                jnp.array(batch_obs),
                jnp.array(batch_act),
                cfg.aux_loss_coef,
                dk,
            )
            epoch_loss += float(loss)
            epoch_l1 += float(info["l1"])
            epoch_aux += float(info["aux"])

        epoch_loss /= steps_per_epoch
        epoch_l1 /= steps_per_epoch
        epoch_aux /= steps_per_epoch
        dt = time.time() - t0

        # ── Evaluate ──
        if epoch % cfg.eval_every == 0 or epoch == 1:
            val_mse = eval_on_starts(state, obs, act, val_starts, cfg.seq_len, cfg.chunk_size, cfg.batch_size)
            marker = ""
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                _save_ckpt(state, cfg.ckpt_dir / "best")
                marker = " ★"
            print(
                f"Epoch {epoch:3d}/{cfg.num_epochs}  "
                f"loss={epoch_loss:.5f} l1={epoch_l1:.5f} aux={epoch_aux:.5f}  "
                f"val_l1={val_mse:.5f}{marker}  "
                f"({dt:.1f}s)"
            )
        else:
            print(
                f"Epoch {epoch:3d}/{cfg.num_epochs}  "
                f"loss={epoch_loss:.5f} l1={epoch_l1:.5f} aux={epoch_aux:.5f}  "
                f"({dt:.1f}s)"
            )

    # ── 6. Save final ──
    _save_ckpt(state, cfg.ckpt_dir / "final")
    # Copy normalisation stats into checkpoint dirs
    import shutil as _sh
    for _sub in ("best", "final"):
        _dst = cfg.ckpt_dir / _sub / "dataset_stats.npz"
        if not _dst.exists():
            _sh.copy2(str(stats_path), str(_dst))
    print(f"\n✓ Training done.  Best val L1 = {best_val_mse:.6f}")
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
