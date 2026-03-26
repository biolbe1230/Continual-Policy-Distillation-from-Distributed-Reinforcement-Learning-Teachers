"""
RoboTwin HDF5 data loader.

HDF5 structure per episode:
  endpose/left_endpose   (T, 7)   endpose/left_gripper   (T,)
  endpose/right_endpose  (T, 7)   endpose/right_gripper  (T,)
  joint_action/vector    (T, 14)
  observation/{head,left,right}_camera/rgb  (T,) bytes-encoded JPEG

We build sequences of length `seq_len` with proprioceptive state + image
features concatenated, plus corresponding actions as labels.
"""
from __future__ import annotations

import io
import pathlib
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
from PIL import Image

from .config import RoboTwinDataConfig, PROPRIO_DIM, ACTION_DIM


# ─────────────── Low-level helpers ───────────────

def _read_seed_file(path: pathlib.Path) -> List[int]:
    """Return list of valid episode indices from seed.txt."""
    text = path.read_text().strip()
    if not text:
        return []
    return [int(x) for x in text.split()]


def _decode_jpeg_bytes(raw: bytes, size: Tuple[int, int]) -> np.ndarray:
    """Decode a JPEG byte-string into an (H, W, 3) uint8 array, resized."""
    img = Image.open(io.BytesIO(raw))
    img = img.convert("RGB").resize(size, Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def load_episode(
    hdf5_path: pathlib.Path,
    cameras: List[str],
    image_size: Tuple[int, int],
    use_images: bool = True,
) -> Dict[str, np.ndarray]:
    """Load a single HDF5 episode and return arrays.

    Returns dict with keys:
      proprio    (T, 16)   float32
      actions    (T, 14)   float32
      images     (T, N_cam, H, W, 3) uint8   (only if use_images)
    """
    with h5py.File(str(hdf5_path), "r") as f:
        left_ep = np.asarray(f["endpose/left_endpose"], dtype=np.float32)   # (T,7)
        left_gr = np.asarray(f["endpose/left_gripper"], dtype=np.float32)   # (T,)
        right_ep = np.asarray(f["endpose/right_endpose"], dtype=np.float32) # (T,7)
        right_gr = np.asarray(f["endpose/right_gripper"], dtype=np.float32) # (T,)

        proprio = np.concatenate(
            [left_ep, left_gr[:, None], right_ep, right_gr[:, None]], axis=-1
        )  # (T, 16)

        actions = np.asarray(f["joint_action/vector"], dtype=np.float32)  # (T, 14)

        result: Dict[str, np.ndarray] = {"proprio": proprio, "actions": actions}

        if use_images:
            cam_list = []
            for cam in cameras:
                rgb_raw = f[f"observation/{cam}/rgb"]
                frames = []
                for t in range(len(rgb_raw)):
                    raw_bytes = rgb_raw[t]
                    if isinstance(raw_bytes, bytes):
                        frame = _decode_jpeg_bytes(raw_bytes, image_size)
                    else:
                        frame = _decode_jpeg_bytes(bytes(raw_bytes), image_size)
                    frames.append(frame)
                cam_list.append(np.stack(frames, axis=0))  # (T, H, W, 3)
            result["images"] = np.stack(cam_list, axis=1)  # (T, N_cam, H, W, 3)

    return result


# ─────────────── Per-task cache (npz) ───────────────

def _task_cache_path(cache_dir: pathlib.Path, task: str) -> pathlib.Path:
    return cache_dir / f"{task}.npz"


def save_task_cache(cache_dir: pathlib.Path, task: str, ds: Dict[str, np.ndarray]) -> None:
    """Save a single task's flat dataset to an .npz file."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(_task_cache_path(cache_dir, task)), **ds)


def load_task_cache(cache_dir: pathlib.Path, task: str) -> Optional[Dict[str, np.ndarray]]:
    """Load a cached task dataset, or return None if not cached."""
    p = _task_cache_path(cache_dir, task)
    if not p.exists():
        return None
    data = np.load(str(p))
    return {k: data[k] for k in data.files}


# ─────────────── Dataset builder ───────────────

def build_task_dataset(
    cfg: RoboTwinDataConfig,
    task: str,
    compute_image_features_fn=None,
    cache_dir: Optional[pathlib.Path] = None,
) -> Dict[str, np.ndarray]:
    """Load all valid episodes for one task and concatenate into flat arrays.

    If `compute_image_features_fn` is provided, it is called on the images
    to produce (T, feat_dim) features that are concatenated with proprio.

    Returns dict:
      observations  (N, obs_dim)   float32
      actions       (N, 14)        float32
      dones         (N,)           bool
      episode_ids   (N,)           int32
    """
    # Try cache first
    if cache_dir is not None:
        cached = load_task_cache(cache_dir, task)
        if cached is not None:
            print(f"    [cache hit] {task}")
            return cached

    hdf5_dir = cfg.task_hdf5_dir(task)
    valid_ids = _read_seed_file(cfg.task_seed_file(task))

    if cfg.max_episodes_per_task is not None:
        valid_ids = valid_ids[: cfg.max_episodes_per_task]

    all_obs, all_act, all_done, all_ep_id = [], [], [], []

    for ep_idx in valid_ids:
        ep_path = hdf5_dir / f"episode{ep_idx}.hdf5"
        if not ep_path.exists():
            continue

        try:
            ep = load_episode(ep_path, cfg.cameras, cfg.image_size, cfg.use_images)
        except (OSError, Exception) as exc:
            print(f"    [WARN] Skipping {ep_path.name}: {exc}")
            continue
        T = ep["proprio"].shape[0]

        # Build observation vector
        if cfg.use_images and compute_image_features_fn is not None:
            img_feats = compute_image_features_fn(ep["images"])  # (T, feat_dim)
            obs = np.concatenate([ep["proprio"], img_feats], axis=-1)
        else:
            obs = ep["proprio"]

        done = np.zeros(T, dtype=bool)
        done[-1] = True

        all_obs.append(obs)
        all_act.append(ep["actions"])
        all_done.append(done)
        all_ep_id.append(np.full(T, ep_idx, dtype=np.int32))

    if not all_obs:
        raise RuntimeError(f"No valid episodes found for task '{task}' in {hdf5_dir}")

    ds = {
        "observations": np.concatenate(all_obs, axis=0).astype(np.float32),
        "actions": np.concatenate(all_act, axis=0).astype(np.float32),
        "dones": np.concatenate(all_done, axis=0),
        "episode_ids": np.concatenate(all_ep_id, axis=0),
    }

    # Write cache
    if cache_dir is not None:
        save_task_cache(cache_dir, task, ds)
        print(f"    [cache saved] {task}")

    return ds


def build_multitask_dataset(
    cfg: RoboTwinDataConfig,
    tasks: Optional[List[str]] = None,
    compute_image_features_fn=None,
    cache_dir: Optional[pathlib.Path] = None,
) -> Dict[str, np.ndarray]:
    """Build a merged dataset over multiple tasks.

    Adds ``task_id`` (int) column, where the int index is the position of the
    task in `tasks`.

    Returns dict:
      observations  (N, obs_dim)
      actions       (N, 14)
      action_means  (N, 14)    — same as actions (demo is deterministic)
      action_stds   (N, 14)    — small constant σ
      dones         (N,)
      task_id       (N,)
    """
    tasks = tasks or cfg.tasks
    all_obs, all_act, all_done, all_tid = [], [], [], []

    for tid, task in enumerate(tasks):
        print(f"  Loading task {tid}: {task} ...")
        ds = build_task_dataset(cfg, task, compute_image_features_fn, cache_dir=cache_dir)
        n = ds["observations"].shape[0]
        all_obs.append(ds["observations"])
        all_act.append(ds["actions"])
        all_done.append(ds["dones"])
        all_tid.append(np.full(n, tid, dtype=np.int32))

    obs = np.concatenate(all_obs, axis=0)
    act = np.concatenate(all_act, axis=0)
    dones = np.concatenate(all_done, axis=0)
    task_id = np.concatenate(all_tid, axis=0)

    # For BC from demos, action_means = action and action_stds = small constant
    action_stds = np.full_like(act, 0.01)

    return {
        "observations": obs,
        "actions": act,
        "action_means": act.copy(),
        "action_stds": action_stds,
        "dones": dones,
        "task_id": task_id,
    }


# ─────────────── Sequence windowing ───────────────

def make_sequence_dataset(
    flat_dataset: Dict[str, np.ndarray],
    seq_len: int,
) -> Dict[str, np.ndarray]:
    """Convert a flat dataset into (N_windows, seq_len, ...) arrays.

    Only creates windows that do not cross episode boundaries (dones).
    The last timestep's action in each window is the prediction target.
    """
    obs = flat_dataset["observations"]
    act = flat_dataset["actions"]
    act_means = flat_dataset["action_means"]
    act_stds = flat_dataset["action_stds"]
    dones = flat_dataset["dones"]
    task_id = flat_dataset["task_id"]

    N = obs.shape[0]
    valid_starts = []
    for i in range(N - seq_len + 1):
        # No done inside the window (except possibly at the last step)
        if not np.any(dones[i : i + seq_len - 1]):
            valid_starts.append(i)

    valid_starts = np.array(valid_starts)
    n_windows = len(valid_starts)

    obs_dim = obs.shape[-1]
    act_dim = act.shape[-1]

    seq_obs = np.zeros((n_windows, seq_len, obs_dim), dtype=np.float32)
    seq_act = np.zeros((n_windows, seq_len, act_dim), dtype=np.float32)
    seq_act_means = np.zeros((n_windows, seq_len, act_dim), dtype=np.float32)
    seq_act_stds = np.zeros((n_windows, seq_len, act_dim), dtype=np.float32)
    seq_dones = np.zeros((n_windows, seq_len), dtype=bool)
    seq_tid = np.zeros((n_windows,), dtype=np.int32)

    for idx, start in enumerate(valid_starts):
        end = start + seq_len
        seq_obs[idx] = obs[start:end]
        seq_act[idx] = act[start:end]
        seq_act_means[idx] = act_means[start:end]
        seq_act_stds[idx] = act_stds[start:end]
        seq_dones[idx] = dones[start:end]
        seq_tid[idx] = task_id[start]

    return {
        "observations": seq_obs,        # (W, S, obs_dim)
        "actions": seq_act,              # (W, S, act_dim)
        "action_means": seq_act_means,   # (W, S, act_dim)
        "action_stds": seq_act_stds,     # (W, S, act_dim)
        "dones": seq_dones,              # (W, S)
        "task_id": seq_tid,              # (W,)
    }


def train_val_split(
    seq_dataset: Dict[str, np.ndarray],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Randomly split a sequence dataset into train/val."""
    rng = np.random.RandomState(seed)
    n = seq_dataset["observations"].shape[0]
    perm = rng.permutation(n)
    n_val = max(1, int(n * val_ratio))

    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    train_ds = {k: v[train_idx] for k, v in seq_dataset.items()}
    val_ds = {k: v[val_idx] for k, v in seq_dataset.items()}
    return train_ds, val_ds


# ─────────────── On-the-fly windowing (Sequpdate style) ───────────────

def compute_valid_starts(dones: np.ndarray, seq_len: int) -> np.ndarray:
    """Find valid window start indices, mirroring Sequpdate's logic.

    A window ``[i, i+1, …, i+seq_len-1]`` is valid iff no ``done`` flag
    is True inside the first ``seq_len - 1`` positions (the last position
    is allowed to be a terminal step).
    """
    N = len(dones)
    valid = []
    for i in range(N - seq_len + 1):
        if not np.any(dones[i : i + seq_len - 1]):
            valid.append(i)
    return np.array(valid, dtype=np.int64)


def build_batch_from_starts(
    obs: np.ndarray,
    act: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build ``(B, seq_len, dim)`` observation and action windows on-the-fly.

    This avoids pre-materialising all overlapping windows, saving ~seq_len×
    the memory used by ``make_sequence_dataset``.
    """
    batch_obs = np.stack([obs[s : s + seq_len] for s in starts])
    batch_act = np.stack([act[s : s + seq_len] for s in starts])
    return batch_obs, batch_act
