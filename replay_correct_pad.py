import os
os.environ['JAX_PLATFORMS'] = 'cuda'
os.environ['JAX_SKIP_CUDA_CONSTRAINTS_CHECK'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '9'
import numpy as np, jax, jax.numpy as jnp
from flax import serialization
from robotwin.policy import SeqTransformerPolicy, SeqTransformerPolicyConfig, SwitchTransformerBlockConfig
from robotwin.config import ACTION_DIM

CACHE = np.load('robotwin_cache/single_task_resnet/adjust_bottle.npz')
obs_all, act_all, eids = CACHE['observations'], CACHE['actions'], CACHE['episode_ids']
print(f'Cache: obs={obs_all.shape}', flush=True)

SEQ_LEN, OBS_DIM, SEED = 20, 1552, 42
net = SeqTransformerPolicy(
    action_dim=ACTION_DIM, hidden_dim=256, seq_len=SEQ_LEN,
    config=SeqTransformerPolicyConfig(
        network_config=SwitchTransformerBlockConfig(dim=256, use_aux_loss=False, num_experts=8, num_heads=4, causal=True, mult=4, layer_norm_exp=False),
        block_depth=5, multi_token=False, proprio_dim=16, per_cam_feat=512, num_cameras=3, use_tanh=False))

pt = net.init(jax.random.PRNGKey(SEED), jnp.zeros((1, SEQ_LEN, OBS_DIM), dtype=jnp.float32))
with open('robotwin_ckpts/single_task/best/params.msgpack', 'rb') as f:
    params = serialization.from_bytes(pt, f.read())
print(f'Params: {sum(x.size for x in jax.tree_util.tree_leaves(params)):,}', flush=True)

@jax.jit
def predict(params, obs_seq):
    dist, _ = net.apply(params, obs_seq, deterministic=True)
    return dist.mode()

ep0 = eids == eids[0]
ep0_obs, ep0_act = obs_all[ep0], act_all[ep0]
T = ep0_obs.shape[0]
print(f'\nEpisode 0: T={T}', flush=True)

# Test with REPEAT-FIRST padding (matching deploy_policy.py)
print('--- Repeat-first-obs padding ---', flush=True)
obs_cache = []
for t in range(min(T, 25)):
    obs_cache.append(ep0_obs[t])
    if len(obs_cache) < SEQ_LEN:
        pad = [obs_cache[0]] * (SEQ_LEN - len(obs_cache))
        seq = np.stack(pad + list(obs_cache))
    else:
        seq = np.stack(list(obs_cache[-SEQ_LEN:]))
    pred = predict(params, jnp.array(seq[None]))
    pa = np.array(pred[0])
    gt = ep0_act[t]
    mse = float(np.mean((pa - gt)**2))
    print(f't={t:3d} MSE={mse:.6f}  GT_arm1={np.array2string(gt[:7],precision=4,suppress_small=True,max_line_width=200)}  Pred_arm1={np.array2string(pa[:7],precision=4,suppress_small=True,max_line_width=200)}', flush=True)

# Full episode with repeat pad
obs_cache = []
mses = []
for t in range(T):
    obs_cache.append(ep0_obs[t])
    if len(obs_cache) < SEQ_LEN:
        pad = [obs_cache[0]] * (SEQ_LEN - len(obs_cache))
        seq = np.stack(pad + list(obs_cache))
    else:
        seq = np.stack(list(obs_cache[-SEQ_LEN:]))
    pred = predict(params, jnp.array(seq[None]))
    pa = np.array(pred[0])
    mses.append(float(np.mean((pa - ep0_act[t])**2)))
print(f'\n=== REPEAT pad: mean={np.mean(mses):.6f} max={np.max(mses):.6f} min={np.min(mses):.6f} ===', flush=True)
