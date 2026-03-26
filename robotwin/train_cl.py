"""
3-stage Continual Learning trainer for RoboTwin.

Follows the mt25_ours pattern:
  Stage 0: Train on tasks 0–4  (no expansion)
  Stage 1: Expand MoE experts → train on tasks 5–9 + replay
  Stage 2: Expand MoE experts → train on tasks 10–14 + replay

Key mechanisms:
  - MoE expert expansion with Net2WiderNet init
  - Element-wise parameter masking (freeze old, train new)
  - Experience replay with best trajectory selection per task
  - Two-phase per-stage training: gate+experts (round 0) → freeze gate, experts only (remaining)
"""
from __future__ import annotations

import copy
import dataclasses
import pathlib
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core import freeze, unfreeze
from flax.traverse_util import flatten_dict, unflatten_dict
from flax.training.train_state import TrainState
from orbax.checkpoint import PyTreeCheckpointer

from .policy import SeqTransformerPolicyConfig, SwitchTransformerBlockConfig, SeqTransformerPolicy

from .config import (
    RoboTwinDataConfig,
    CL_STAGES,
    ACTION_DIM,
    PROPRIO_DIM,
    ROBOTWIN_TASKS,
)
from .data_loader import (
    build_multitask_dataset,
    build_task_dataset,
    compute_valid_starts,
    build_batch_from_starts,
)
from .train_bc import BCTrainConfig, build_policy, _train_step, eval_on_starts, _save_ckpt, load_ckpt
from .vision_encoder import init_vision_encoder, precompute_image_features


# ─────────────── CL Configuration ───────────────

@dataclass
class CLTrainConfig:
    """Hyper-parameters for 3-stage continual learning."""
    # inherits base BC config
    bc_cfg: BCTrainConfig = field(default_factory=BCTrainConfig)

    # CL-specific
    stages: List[List[str]] = field(default_factory=lambda: CL_STAGES)
    experts_to_add_per_stage: int = 1
    rounds_per_stage: int = 8        # distillation rounds per stage
    epochs_per_round: int = 5        # epochs within each round

    # replay
    use_replay: bool = True
    replay_ratio: float = 0.3       # fraction of replay data in each batch
    max_replay_per_task: int = 500   # max replay windows stored per task

    # freeze strategy
    freeze_gate_after_round: int = 1  # after this round, freeze gate, train experts only

    # checkpoint
    ckpt_dir: pathlib.Path = pathlib.Path("./robotwin_cl_ckpts")
    seed: int = 42


# ─────────────── Element-wise gradient masking ───────────────

def _element_wise_masking(mask_tree):
    """Optax transform: multiply gradients by mask (0 = freeze, 1 = train)."""

    def init_fn(params):
        return optax.EmptyState()

    def update_fn(updates, state, params=None):
        new_updates = jax.tree_map(lambda u, m: u * m, updates, mask_tree)
        return new_updates, state

    return optax.GradientTransformation(init_fn, update_fn)


# ─────────────── Expert expansion ───────────────

def expand_experts(
    state: TrainState,
    net: SeqTransformerPolicy,
    cfg: CLTrainConfig,
    old_num_experts: int,
    num_to_add: int,
    rng: jax.Array,
) -> Tuple[SeqTransformerPolicy, TrainState, int, dict]:
    """Expand MoE experts Net2WiderNet-style.

    Returns (new_net, new_state, new_num_experts, param_mask).
    """
    new_num_experts = old_num_experts + num_to_add

    # Build new network config
    bc = cfg.bc_cfg
    new_block_config = SwitchTransformerBlockConfig(
        dim=bc.moe_dim,
        use_aux_loss=bc.use_aux_loss,
        num_experts=new_num_experts,
        num_heads=bc.num_heads,
        causal=True,
        mult=4,
        layer_norm_exp=False,
    )
    new_policy_config = SeqTransformerPolicyConfig(
        network_config=new_block_config,
        block_depth=bc.block_depth,
        use_tanh=bc.use_tanh,
        multi_token=bc.multi_token,
        proprio_dim=PROPRIO_DIM,
        per_cam_feat=bc.per_cam_feat,
        num_cameras=len(bc.data_cfg.cameras),
    )
    new_net = SeqTransformerPolicy(
        action_dim=ACTION_DIM,
        config=new_policy_config,
        hidden_dim=bc.hidden_size,
        seq_len=bc.seq_len,
    )

    init_key, rng = jax.random.split(rng)
    dummy_obs = jnp.zeros((1, bc.seq_len, bc.obs_dim), dtype=jnp.float32)
    new_params = new_net.init(init_key, dummy_obs)

    # Merge old params into new structure
    new_flat = flatten_dict(unfreeze(new_params))
    old_flat = flatten_dict(unfreeze(state.params))
    merged_flat = {}
    mask_flat = {}

    for key, new_val in new_flat.items():
        mask_flat[key] = jnp.ones_like(new_val, dtype=jnp.float32)

        if key in old_flat:
            old_val = old_flat[key]
            key_str = "/".join(str(k) for k in key)

            # Case A: Gate (router) weights
            if "moe" in key_str and "gate" in key_str and "fc" in key_str:
                if "kernel" in key_str:
                    merged_val = new_val.at[:, :old_num_experts].set(old_val)
                    mask_val = jnp.ones_like(merged_val, dtype=jnp.float32)
                    mask_flat[key] = mask_val
                elif "bias" in key_str:
                    merged_val = new_val.at[:old_num_experts].set(old_val)
                    merged_val = merged_val.at[old_num_experts:].set(-5.0)
                    mask_val = jnp.ones_like(merged_val, dtype=jnp.float32)
                    mask_flat[key] = mask_val
                else:
                    merged_val = old_val
                merged_flat[key] = merged_val

            # Case B: Expert weights
            elif "moe" in key_str and "experts" in key_str:
                merged_val = new_val.at[:old_num_experts, ...].set(old_val)
                # Net2WiderNet: copy from old experts + tiny noise
                source_indices = jnp.array([i % old_num_experts for i in range(num_to_add)])
                source_experts = old_val[source_indices]
                rng, noise_rng = jax.random.split(rng)
                noise = jax.random.normal(noise_rng, source_experts.shape) * 1e-4
                merged_val = merged_val.at[old_num_experts:, ...].set(source_experts + noise)
                merged_flat[key] = merged_val
                # All experts trainable
                mask_flat[key] = jnp.ones_like(merged_val, dtype=jnp.float32)

            # Case C: Shared layers (embed, attention, LN, heads)
            else:
                merged_flat[key] = old_val
                # Freeze shared layers initially
                mask_flat[key] = jnp.zeros_like(old_val, dtype=jnp.float32)
        else:
            merged_flat[key] = new_val
            mask_flat[key] = jnp.ones_like(new_val, dtype=jnp.float32)

    merged_params = freeze(unflatten_dict(merged_flat))
    param_mask = freeze(unflatten_dict(mask_flat))

    # Optimizer with masking
    tx = optax.chain(
        optax.adamw(learning_rate=cfg.bc_cfg.learning_rate, weight_decay=cfg.bc_cfg.weight_decay),
        _element_wise_masking(param_mask),
    )
    new_state = TrainState.create(apply_fn=new_net.apply, params=merged_params, tx=tx)

    print(f"[CL Expand] Experts: {old_num_experts} → {new_num_experts}")
    return new_net, new_state, new_num_experts, param_mask


def _build_gate_freeze_mask(param_mask: dict) -> dict:
    """Given an existing param_mask, produce a new one with gate frozen."""
    flat = flatten_dict(unfreeze(param_mask))
    new_flat = {}
    for key, val in flat.items():
        key_str = "/".join(str(k) for k in key)
        if "moe" in key_str and "gate" in key_str:
            new_flat[key] = jnp.zeros_like(val)
        else:
            new_flat[key] = val
    return freeze(unflatten_dict(new_flat))


def _unfreeze_all_mask(params: dict) -> dict:
    """All-ones mask (everything trainable)."""
    flat = flatten_dict(unfreeze(params))
    mask_flat = {k: jnp.ones_like(v, dtype=jnp.float32) for k, v in flat.items()}
    return freeze(unflatten_dict(mask_flat))


# ─────────────── Replay buffer ───────────────

class ReplayBuffer:
    """Simple per-task replay buffer storing flat data + valid starts."""

    def __init__(self, max_per_task: int = 500, seq_len: int = 20):
        self.max_per_task = max_per_task
        self.seq_len = seq_len
        self._starts: Dict[str, np.ndarray] = {}  # task → valid_starts subset
        self._obs: Dict[str, np.ndarray] = {}      # task → flat obs
        self._act: Dict[str, np.ndarray] = {}      # task → flat act

    def add(self, task_name: str, obs: np.ndarray, act: np.ndarray, valid_starts: np.ndarray):
        """Store replay for a task (subset of valid_starts)."""
        n = len(valid_starts)
        if n > self.max_per_task:
            idx = np.random.choice(n, self.max_per_task, replace=False)
            valid_starts = valid_starts[idx]
        self._starts[task_name] = valid_starts
        self._obs[task_name] = obs
        self._act[task_name] = act

    def sample_windows(self, n: int, rng: np.random.RandomState) -> Optional[Dict[str, np.ndarray]]:
        """Sample n windows uniformly from all stored tasks, built on-the-fly."""
        if not self._starts:
            return None
        # Collect all (obs_ref, act_ref, start) tuples
        all_items = []
        for task, starts in self._starts.items():
            obs = self._obs[task]
            act = self._act[task]
            for s in starts:
                all_items.append((obs, act, s))
        total = len(all_items)
        chosen = rng.choice(total, min(n, total), replace=total < n)

        batch_obs = np.stack([all_items[i][0][all_items[i][2]:all_items[i][2]+self.seq_len] for i in chosen])
        batch_act = np.stack([all_items[i][1][all_items[i][2]:all_items[i][2]+self.seq_len] for i in chosen])
        return {"observations": batch_obs, "actions": batch_act}

    @property
    def task_count(self) -> int:
        return len(self._starts)


# ─────────────── Main CL training loop ───────────────

def train_cl(cfg: CLTrainConfig):
    """3-stage continual learning pipeline."""
    print("=" * 60)
    print("RoboTwin 3-Stage Continual Learning")
    print("=" * 60)

    rng_key = jax.random.PRNGKey(cfg.seed)
    np_rng = np.random.RandomState(cfg.seed)

    # ── Vision encoder ──
    bc = cfg.bc_cfg
    compute_img_fn = None
    enc_params = None
    if bc.data_cfg.use_images:
        print("[Vision] Initialising CNN encoder …")
        _, enc_params = init_vision_encoder(
            image_size=bc.data_cfg.image_size,
            num_cameras=len(bc.data_cfg.cameras),
            per_cam_feat=bc.per_cam_feat,
            seed=cfg.seed,
        )

        def compute_img_fn(images):
            return precompute_image_features(
                images, enc_params,
                per_cam_feat=bc.per_cam_feat,
                num_cameras=len(bc.data_cfg.cameras),
            )

    # ── Build initial policy ──
    print("[Model] Building initial SeqTransformerPolicy …")
    net, state = build_policy(bc)
    num_experts = bc.num_experts
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
    print(f"  Parameters: {n_params:,}  Experts: {num_experts}")

    replay_buf = ReplayBuffer(max_per_task=cfg.max_replay_per_task, seq_len=bc.seq_len)
    cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_seen_tasks: List[str] = []
    best_overall_mse = float("inf")

    # Keep flat data for all previously-seen tasks (for evaluating forgetting)
    prev_flat_obs: Optional[np.ndarray] = None
    prev_flat_act: Optional[np.ndarray] = None
    prev_val_starts: Optional[np.ndarray] = None

    for stage_idx, stage_tasks in enumerate(cfg.stages):
        print(f"\n{'='*60}")
        print(f"  STAGE {stage_idx + 1} / {len(cfg.stages)}")
        print(f"  Tasks: {stage_tasks}")
        print(f"{'='*60}")

        # ── Expert expansion (stage > 0) ──
        param_mask = None
        if stage_idx > 0:
            rng_key, expand_key = jax.random.split(rng_key)
            net, state, num_experts, param_mask = expand_experts(
                state, net, cfg, num_experts, cfg.experts_to_add_per_stage, expand_key,
            )
            n_params = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
            print(f"  Parameters after expansion: {n_params:,}")

        # ── Load flat data for current stage ──
        data_cfg_stage = dataclasses.replace(bc.data_cfg, tasks=stage_tasks)
        print(f"[Data] Loading stage {stage_idx + 1} data …")
        flat_ds = build_multitask_dataset(data_cfg_stage, compute_image_features_fn=compute_img_fn,
                                          cache_dir=bc.cache_dir)
        obs = flat_ds["observations"]
        act = flat_ds["actions"]
        dones = flat_ds["dones"]
        task_ids = flat_ds["task_id"]
        print(f"  Flat samples: {obs.shape[0]}")

        # Compute valid starts (on-the-fly windowing)
        valid_starts = compute_valid_starts(dones, bc.seq_len)
        rng_split = np.random.RandomState(cfg.seed + stage_idx)
        perm = rng_split.permutation(len(valid_starts))
        n_val = max(1, int(len(valid_starts) * bc.data_cfg.val_ratio))
        val_starts = valid_starts[perm[:n_val]]
        train_starts = valid_starts[perm[n_val:]]
        n_train = len(train_starts)
        print(f"  Train starts: {n_train}  Val starts: {len(val_starts)}")

        # Store replay for current stage tasks
        for tid, task in enumerate(stage_tasks):
            # Get valid starts belonging to this task
            task_mask = np.array([task_ids[s] == tid for s in train_starts])
            task_starts = train_starts[task_mask]
            if len(task_starts) > 0:
                replay_buf.add(task, obs, act, task_starts)

        best_stage_mse = float("inf")
        dropout_key = jax.random.PRNGKey(cfg.seed + stage_idx * 100)

        # ── Training rounds ──
        for rnd in range(cfg.rounds_per_stage):
            print(f"\n--- Stage {stage_idx+1} Round {rnd+1}/{cfg.rounds_per_stage} ---")
            t0 = time.time()

            # Phase switch: freeze gate after first round (for expansion stages)
            if stage_idx > 0 and rnd == cfg.freeze_gate_after_round and param_mask is not None:
                print("[CL] Freezing gate, training experts only …")
                gate_mask = _build_gate_freeze_mask(param_mask)
                tx = optax.chain(
                    optax.adamw(learning_rate=bc.learning_rate, weight_decay=bc.weight_decay),
                    _element_wise_masking(gate_mask),
                )
                state = TrainState.create(apply_fn=net.apply, params=state.params, tx=tx)

            steps_per_epoch = max(1, n_train // bc.batch_size)

            for ep in range(cfg.epochs_per_round):
                shuffled_idx = np_rng.permutation(n_train)
                epoch_loss = 0.0

                for step in range(steps_per_epoch):
                    idx = shuffled_idx[step * bc.batch_size : (step + 1) * bc.batch_size]
                    if len(idx) == 0:
                        continue

                    starts = train_starts[idx]
                    b_obs, b_act = build_batch_from_starts(obs, act, starts, bc.seq_len)
                    b_obs = jnp.array(b_obs)
                    b_act = jnp.array(b_act)

                    # Mix replay data
                    if cfg.use_replay and replay_buf.task_count > len(stage_tasks):
                        n_replay = max(1, int(bc.batch_size * cfg.replay_ratio))
                        replay_sample = replay_buf.sample_windows(n_replay, np_rng)
                        if replay_sample is not None:
                            b_obs = jnp.concatenate([b_obs, jnp.array(replay_sample["observations"])], axis=0)
                            b_act = jnp.concatenate([b_act, jnp.array(replay_sample["actions"])], axis=0)

                    dropout_key, dk = jax.random.split(dropout_key)
                    state, loss, info = _train_step(state, b_obs, b_act, bc.aux_loss_coef, dk)
                    epoch_loss += float(loss)

                epoch_loss /= steps_per_epoch

            # ── Evaluate current stage (batched) ──
            val_mse_cur = eval_on_starts(state, obs, act, val_starts, bc.seq_len, bc.batch_size)

            # ── Evaluate previous stages (batched) ──
            val_mse_prev = float("nan")
            if prev_flat_obs is not None and prev_val_starts is not None and len(prev_val_starts) > 0:
                val_mse_prev = eval_on_starts(
                    state, prev_flat_obs, prev_flat_act, prev_val_starts, bc.seq_len, bc.batch_size
                )
                val_mse_prev = eval_on_starts(
                    state, prev_flat_obs, prev_flat_act, prev_val_starts, bc.seq_len, bc.batch_size
                )

            dt = time.time() - t0
            marker = ""
            combined_mse = val_mse_cur if np.isnan(val_mse_prev) else (val_mse_cur + val_mse_prev) / 2
            if combined_mse < best_stage_mse:
                best_stage_mse = combined_mse
                _save_ckpt(state, cfg.ckpt_dir / f"stage{stage_idx+1}_best")
                marker = " ★"

            print(
                f"  Round {rnd+1}  loss={epoch_loss:.5f}  "
                f"val_mse_cur={val_mse_cur:.5f}  val_mse_prev={val_mse_prev:.5f}  "
                f"combined={combined_mse:.5f}{marker}  ({dt:.1f}s)"
            )

        # ── End of stage: update previous task data for future eval ──
        all_seen_tasks.extend(stage_tasks)

        # Build merged flat data for all seen tasks (for evaluating forgetting)
        if stage_idx < len(cfg.stages) - 1:
            prev_data_cfg = dataclasses.replace(bc.data_cfg, tasks=all_seen_tasks)
            prev_flat = build_multitask_dataset(
                prev_data_cfg, compute_image_features_fn=compute_img_fn, cache_dir=bc.cache_dir
            )
            prev_flat_obs = prev_flat["observations"]
            prev_flat_act = prev_flat["actions"]
            prev_dones = prev_flat["dones"]
            all_prev_starts = compute_valid_starts(prev_dones, bc.seq_len)
            rng_prev = np.random.RandomState(cfg.seed + 999)
            perm_prev = rng_prev.permutation(len(all_prev_starts))
            n_prev_val = max(1, int(len(all_prev_starts) * bc.data_cfg.val_ratio))
            prev_val_starts = all_prev_starts[perm_prev[:n_prev_val]]

        # Reload best stage checkpoint
        best_path = cfg.ckpt_dir / f"stage{stage_idx+1}_best"
        if best_path.exists():
            state = load_ckpt(state, best_path)
            print(f"[CL] Loaded best Stage {stage_idx+1} checkpoint (MSE={best_stage_mse:.5f})")

        # Unfreeze all for next stage
        if stage_idx < len(cfg.stages) - 1:
            all_mask = _unfreeze_all_mask(state.params)
            tx = optax.chain(
                optax.adamw(learning_rate=bc.learning_rate, weight_decay=bc.weight_decay),
                _element_wise_masking(all_mask),
            )
            state = TrainState.create(apply_fn=net.apply, params=state.params, tx=tx)

        if best_stage_mse < best_overall_mse:
            best_overall_mse = best_stage_mse
            _save_ckpt(state, cfg.ckpt_dir / "best_overall")

    # ── Final save ──
    _save_ckpt(state, cfg.ckpt_dir / "final")

    print(f"\n{'='*60}")
    print(f"CL Training complete.  Best overall MSE = {best_overall_mse:.6f}")
    print(f"Checkpoints in {cfg.ckpt_dir}")
    print(f"{'='*60}")
    return state
