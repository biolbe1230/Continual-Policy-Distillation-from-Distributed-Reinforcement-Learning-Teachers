import os
os.environ['JAX_PLATFORMS'] = 'cpu'
import numpy as np
import jax
import jax.numpy as jnp
from flax import serialization
import sys
sys.path.insert(0, '.')
from robotwin.policy import SeqTransformerPolicy, SeqTransformerPolicyConfig, SwitchTransformerBlockConfig
from robotwin.config import ACTION_DIM, PROPRIO_DIM
obs_dim = PROPRIO_DIM + 3 * 512
policy_cfg = SeqTransformerPolicyConfig(
    network_config=SwitchTransformerBlockConfig(dim=256, use_aux_loss=False, num_experts=8, num_heads=4, causal=True, mult=4, layer_norm_exp=False),
    block_depth=5, multi_token=True, proprio_dim=PROPRIO_DIM, per_cam_feat=512, num_cameras=3, use_tanh=False,
)
net = SeqTransformerPolicy(action_dim=ACTION_DIM, config=policy_cfg, hidden_dim=256, seq_len=20, chunk_size=10)
template = net.init(jax.random.PRNGKey(42), jnp.zeros((1, 20, obs_dim)))
with open('robotwin_ckpts/adjust_bottle/best/params.msgpack', 'rb') as f:
    new_params = serialization.from_bytes(template, f.read())
with open('robotwin_ckpts/best/params.msgpack', 'rb') as f:
    old_params = serialization.from_bytes(template, f.read())
leaves_new = jax.tree_util.tree_leaves(new_params)
leaves_old = jax.tree_util.tree_leaves(old_params)
n_diff = sum(1 for a, b in zip(leaves_new, leaves_old) if np.abs(np.array(a) - np.array(b)).max() > 0)
print(f'Total leaves: {len(leaves_new)}, differ: {n_diff}')
dummy = jnp.zeros((1, 20, obs_dim))
dist_new, _ = net.apply(new_params, dummy, deterministic=True)
dist_old, _ = net.apply(old_params, dummy, deterministic=True)
r_new = np.array(dist_new.mode()); r_old = np.array(dist_old.mode())
print(f'New pred: mean={r_new.mean():.6f} std={r_new.std():.6f} range=[{r_new.min():.4f},{r_new.max():.4f}]')
print(f'Old pred: mean={r_old.mean():.6f} std={r_old.std():.6f} range=[{r_old.min():.4f},{r_old.max():.4f}]')
new_st = np.load('robotwin_ckpts/adjust_bottle/best/dataset_stats.npz')
old_st = np.load('robotwin_ckpts/best/dataset_stats.npz')
print(f'\n=== Action stats ===')
np.set_printoptions(precision=4, suppress=True)
print(f'New act_mean: {new_st["act_mean"]}')
print(f'New act_std:  {new_st["act_std"]}')
print(f'Old act_mean: {old_st["act_mean"]}')
print(f'Old act_std:  {old_st["act_std"]}')
c_new = r_new[0].reshape(10, 14); c_old = r_old[0].reshape(10, 14)
a_new = c_new[0] * new_st['act_std'] + new_st['act_mean']
a_old = c_old[0] * old_st['act_std'] + old_st['act_mean']
print(f'\nNew denorm action[0]: {a_new}')
print(f'Old denorm action[0]: {a_old}')
print(f'\n=== Obs stats (proprio 0:14) ===')
print(f'New obs_mean[:14]: {new_st["obs_mean"][:14]}')
print(f'Old obs_mean[:14]: {old_st["obs_mean"][:14]}')
