import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
import numpy as np
import functools

from dataclasses import dataclass
from metaworld_algorithms.config.networks import (
    TaskEmbedderConfig,
)
from metaworld_algorithms.rl.networks import (
    TaskEmbedder,
)
from collections import defaultdict
from jax.debug import print as jprint

@dataclass
class TEConfig:
    learning_rate: float = 3e-4
    policy_config: TaskEmbedderConfig = TaskEmbedderConfig(
        hidden_dim=256,
    )
    obs_dim: int = 39,
    seq_len: int = 500,
    act_dim: int = 4,
    temperature: float = 0.1,
    batch_size : int = 32,

@functools.partial(jax.jit, static_argnames=('model', 'tx', 'temperature'))
def _train_step(params, opt_state, batch, model, tx, temperature):
    obs = batch['observations']
    actions = batch['action_means']
    rewards = batch['rewards']
    task_ids = batch['task_id']

    def loss_fn(p):
        # Forward pass
        # obs: (B, T, D_o), act: (B, T, D_a), rew: (B, T, D_r)
        # Note: model expects these dimensions.
        z = model.apply({'params': p}, obs, actions, rewards)
        
        # Cosine Similarity
        z_norm = z / (jnp.linalg.norm(z, axis=-1, keepdims=True) + 1e-8)
        sim = jnp.matmul(z_norm, z_norm.T) / temperature
        
        # InfoNCE Loss
        labels = (task_ids[:, None] == task_ids[None, :])
        mask = ~jnp.eye(labels.shape[0], dtype=bool) # Exclude self-comparison
        
        sim = jnp.where(mask, sim, -1e9) # Mask out self from denominators/max
        pos_mask = labels & mask
        
        exp_sim = jnp.exp(sim)
        pos_exp_sim = jnp.sum(exp_sim * pos_mask, axis=1)
        denom = jnp.sum(exp_sim, axis=1) + 1e-8
        
        # If pos_exp_sim is 0 (no positive pairs), the loss term becomes -log(1e-8).
        # We assume batch construction ensures pairs.
        loss = -jnp.log(pos_exp_sim / denom + 1e-8)
        
        return jnp.mean(loss), z

    (loss, z), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    updates, new_opt_state = tx.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)
    return new_params, new_opt_state, loss, z


class TE:
    def __init__(self, config, policy_config, lr=3e-4, seed=42):
        # Ensure policy config sequence length matches the data concatenation strategy (s, a, r)
        # We use object.__setattr__ because the dataclass might be frozen
        target_seq_len = config.seq_len * 3
        if policy_config.seq_len != target_seq_len:
            object.__setattr__(policy_config, 'seq_len', target_seq_len)

        self.model = TaskEmbedder(policy_config)
        self.temperature = config.temperature
        self.tx = optax.adam(learning_rate=lr)
        self.lr = lr
        self.batch_size = config.batch_size
        self.config = config

        # ==== 构造 dummy 输入 ====
        # Batch size 1, sequence length matching config
        dummy_obs = jnp.zeros((1, config.seq_len, config.obs_dim), dtype=jnp.float32)
        dummy_act = jnp.zeros((1, config.seq_len, config.act_dim), dtype=jnp.float32)
        dummy_rew = jnp.zeros((1, config.seq_len, 1), dtype=jnp.float32)

        # ==== 初始化参数 ====
        self.key = jax.random.PRNGKey(seed)
        init_dict = self.model.init(self.key, dummy_obs, dummy_act, dummy_rew)
        self.params = init_dict['params']

        # ==== 初始化优化器状态 ====
        self.opt_state = self.tx.init(self.params)

    def initialize(self, rng, example_batch):
        """初始化参数和优化器"""
        params = self.model.init(
            rng, example_batch["s"], example_batch["a"], example_batch["r"]
        )
        tx = optax.adam(self.lr)
        opt_state = tx.init(params)
        return params, tx, opt_state

    def update(self, trajectories):
        standard_seq_len = self.config.seq_len
        
        # 1. Pre-process and Group Data by Task ID
        data_by_task = defaultdict(list)
        
        def pad_array(arr, target_len):
            curr_len = len(arr)
            if curr_len >= target_len:
                return arr[:target_len]
            # Handle 1D or ND arrays
            if arr.ndim == 1:
                return np.pad(arr, (0, target_len - curr_len), mode='constant')
            return np.pad(arr, ((0, target_len - curr_len),) + ((0, 0),) * (arr.ndim - 1), mode='constant')

        for trajectory in trajectories:
            obs = pad_array(trajectory['observations'], standard_seq_len)
            act = pad_array(trajectory['action_means'], standard_seq_len)
            rew = pad_array(trajectory['rewards'], standard_seq_len)
            
            # Ensure proper dimensions (T, D) by removing singleton middle dimension if present
            if obs.ndim == 3 and obs.shape[1] == 1:
                obs = np.squeeze(obs, axis=1)
            if act.ndim == 3 and act.shape[1] == 1:
                act = np.squeeze(act, axis=1)

            tid = trajectory['task_id']
            # Ensure proper dimensions
            if rew.ndim == 1: rew = rew[..., None]
            
            data_by_task[tid].append({
                'observations': obs,
                'action_means': act,
                'rewards': rew,
                'task_id': tid
            })

        # 2. Filter out tasks with < 2 samples to prevent InfoNCE failure
        valid_tasks = [tid for tid, data in data_by_task.items() if len(data) >= 2]
        
        if not valid_tasks:
            # Fallback or warn?
            # If we simply return, training stalls.
            # But we can't do contrastive learning with singletons easily without other techniques.
            # We'll print a warning and return.
            print("Warning: No tasks with >= 2 trajectories found. Skipping update.")
            return self, {"loss": 0.0}

        # 3. Construct Balanced Batches
        # Ensure we have at least 1 positive pair per task in batch.
        
        # Prepare indices
        task_indices = {tid: np.arange(len(data_by_task[tid])) for tid in valid_tasks}
        
        self.key, rng = jax.random.split(self.key)
        np_rng = np.random.default_rng(np.array(rng)[0]) # Seeding numpy RNG
        
        # Collect pairs
        all_pairs = []
        for tid in valid_tasks:
            np_rng.shuffle(task_indices[tid])
            idxs = task_indices[tid]
            # Use as many pairs as possible
            n_pairs = len(idxs) // 2
            for i in range(n_pairs):
                idx1, idx2 = idxs[2*i], idxs[2*i+1]
                all_pairs.append((tid, idx1))
                all_pairs.append((tid, idx2)) # Add both to list, they will be adjacent
        
        # Shuffle PAIR UNITS (chunks of 2)
        # Reshape to (-1, 2, 2) where last 2 is (tid, idx)
        pair_units = []
        for i in range(0, len(all_pairs), 2):
            pair_units.append( [all_pairs[i], all_pairs[i+1]] )
        
        # Shuffle the units
        # We need to manually shuffle list of lists
        # Using numpy shuffle on indices of units
        unit_indices = np.arange(len(pair_units))
        np_rng.shuffle(unit_indices)
        
        shuffled_pair_units = [pair_units[i] for i in unit_indices]
        
        # Flatten back for batching logic simplicity
        flat_pairs_shuffled = []
        for unit in shuffled_pair_units:
            flat_pairs_shuffled.extend(unit)
            
        # Determine batch size (must be even since we add pairs)
        bs = self.batch_size
        if bs % 2 != 0: bs += 1
        
        total_loss = 0.0
        num_batches = 0
        
        for i in range(0, len(flat_pairs_shuffled), bs):
            batch_items_indices = flat_pairs_shuffled[i : i + bs]
            # If last batch is too small or odd (shouldn't be odd if we added pairs), handle it
            if len(batch_items_indices) < 2: continue
            
            # Construct Batch Data
            b_obs, b_act, b_rew, b_tid = [], [], [], []
            for tid, idx in batch_items_indices:
                d = data_by_task[tid][idx]
                b_obs.append(d['observations'])
                b_act.append(d['action_means'])
                b_rew.append(d['rewards'])
                b_tid.append(d['task_id'])
            
            jax_batch = {
                'observations': jnp.array(np.stack(b_obs)),
                'action_means': jnp.array(np.stack(b_act)),
                'rewards': jnp.array(np.stack(b_rew)),
                'task_id': jnp.array(np.stack(b_tid))
            }
            
            self.params, self.opt_state, loss, z = _train_step(
                self.params, self.opt_state, jax_batch, self.model, self.tx, self.temperature
            )
            total_loss += loss
            num_batches += 1
            
        avg_loss = total_loss / max(num_batches, 1)
        # print(f"✅ **Update Complete - Avg Loss: {avg_loss:.4f}**")
        return self, {"loss": float(avg_loss)}

    def get_embedding(self, trajectory: dict):
        standard_seq_len = self.config.seq_len

        def pad_to_fixed_length(arr, target_len):
            curr_len = len(arr)
            if curr_len >= target_len:
                return arr[:target_len]
            # Handle 1D or ND
            if arr.ndim == 1:
                return np.pad(arr, (0, target_len - curr_len), mode='constant')
            return np.pad(arr, ((0, target_len - curr_len),) + ((0, 0),) * (arr.ndim - 1), mode='constant')

        obs_traj = pad_to_fixed_length(trajectory['observations'], standard_seq_len)
        act_traj = pad_to_fixed_length(trajectory['action_means'], standard_seq_len)
        rew_traj = pad_to_fixed_length(trajectory['rewards'], standard_seq_len)
        
        if obs_traj.ndim == 3 and obs_traj.shape[1] == 1:
            obs_traj = np.squeeze(obs_traj, axis=1)
        if act_traj.ndim == 3 and act_traj.shape[1] == 1:
            act_traj = np.squeeze(act_traj, axis=1)

        if rew_traj.ndim == 1: rew_traj = rew_traj[..., None]

        obs_batch = jnp.expand_dims(obs_traj, axis=0) # (1, T, D)
        actions_batch = jnp.expand_dims(act_traj, axis=0)
        rewards_batch = jnp.expand_dims(rew_traj, axis=0)
        
        # No squeeze needed for (1, T, D) -> Network handles it
        # If network expects (B, T, D), then (1, T, D) is correct.
        
        z_batch = self.model.apply({'params': self.params}, obs_batch, actions_batch, rewards_batch)
        z_single = jnp.squeeze(z_batch, axis=0)
        return z_single

