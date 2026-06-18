from collections.abc import Callable
import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.debug import print as jprint
from typing import Optional, Tuple, Dict, Any
from metaworld_algorithms.config.utils import Activation, Initializer
from metaworld_algorithms.config.nn import CBPSwitchTransformerBlockConfig, WrapperSwitchTransformerConfig
from metaworld_algorithms.nn.utils import name_prefix
from metaworld_algorithms.config.envs import EnvConfig
import math

# --- Helper Functions for CBP ---

def get_layer_bound(dim_in: int, init: str = 'kaiming', gain: float = 1.0) -> float:
    """Calculates the uniform distribution bound for initialization."""
    if init == 'default':
        return math.sqrt(1 / dim_in)
    elif init == 'xavier':
        return gain * math.sqrt(6 / (dim_in + dim_in)) # Approximation for output dim usually
    elif init == 'lecun':
        return math.sqrt(3 / dim_in)
    else: # kaiming / he
        return gain * math.sqrt(3 / dim_in)

def calculate_gain(act_type: str = 'relu') -> float:
    """Approximation of torch.nn.init.calculate_gain"""
    if act_type in ['relu', 'leaky_relu', 'gelu']:
        return math.sqrt(2.0)
    elif act_type == 'tanh':
        return 5.0 / 3
    return 1.0

# --- CBP FeedForward Implementation ---

class FeedForward(nn.Module):
    """
    FeedForward network with Continual Backpropagation (CBP) support.
    Replaces the original MLP.
    """
    dim: int  # output dim
    mult: int = 4
    post_act_ln: bool = False
    dropout: float = 0.05
    no_bias: bool = False
    
    # CBP Hyperparameters
    replacement_rate: float = 1e-4
    maturity_threshold: int = 100
    decay_rate: float = 0.99  # Moving average decay for features/utility
    init_type: str = 'kaiming'
    
    def setup(self):
        self.activation = Activation.GELU
        self.hidden_dim = self.dim * self.mult
        
        # Layers
        self.fc1 = nn.Dense(self.hidden_dim, use_bias=not self.no_bias)
        self.fc2 = nn.Dense(self.dim, use_bias=not self.no_bias)
        self.dropout_layer = nn.Dropout(rate=self.dropout)
        
        # CBP State (stored in 'cbp' collection)
        # ages: Tracks how long a feature (neuron) has existed
        self.ages = self.variable('cbp', 'ages', 
                                  lambda s: jnp.zeros(s, dtype=jnp.int32), 
                                  (self.hidden_dim,))
        
        # feature_ma: Moving average of absolute feature activation |h|
        self.feature_ma = self.variable('cbp', 'feature_ma', 
                                        lambda s: jnp.zeros(s, dtype=jnp.float32), 
                                        (self.hidden_dim,))
        
        # accumulated_num_features_to_replace: Accumulator for fractional replacement rates
        self.acc_replacement = self.variable('cbp', 'acc_replacement', 
                                             lambda s: jnp.zeros(s, dtype=jnp.float32),
                                             (1,))
        

    def __call__(self, x: jax.Array, deterministic: bool = True):
        # 1. First Layer Projection
        h_pre = self.fc1(x)
        h = self.activation(h_pre)
        
        # 2. CBP Logic: Update Statistics (Only if not deterministic/during training is implied, 
        #    but usually we track if replacement_rate > 0)
        if self.replacement_rate > 0:
            # Update Ages
            self.ages.value += 1
            
            # Update Feature Moving Average (Mean over batch/seq dims)
            # x shape: [Batch, Seq, Dim], h shape: [Batch, Seq, Hidden]
            # Average absolute activation over batch/seq dimensions
            current_abs_mean = jnp.mean(jnp.abs(h), axis=(0, 1)) 
            
            if self.decay_rate > 0:
                self.feature_ma.value = (self.feature_ma.value * self.decay_rate + 
                                         current_abs_mean * (1 - self.decay_rate))
            else:
                self.feature_ma.value = current_abs_mean

        # 3. Rest of Forward Pass
        if self.post_act_ln:
            h = nn.LayerNorm()(h)
        h = self.dropout_layer(h, deterministic=deterministic)
        out = self.fc2(h)
        return out


# --- CBP Re-initialization Function (The "Surgery" Logic) ---

def cbp_reinit(params: Dict, cbp_state: Dict, 
               config: FeedForward, # Pass the config/module instance for hyperparams
               rng: jax.Array) -> Tuple[Dict, Dict]:
    """
    Performs the selective reinitialization of low-utility features.
    Should be called in the training loop (e.g., after optimizer update).
    
    Args:
        params: The parameters of the FeedForward layer (containing fc1, fc2).
        cbp_state: The mutable state of the FeedForward layer (containing ages, feature_ma).
        config: The FeedForward instance (to access config like replacement_rate).
        rng: JAX random key.
    
    Returns:
        new_params, new_cbp_state
    """
    ages = cbp_state['ages']
    feature_ma = cbp_state['feature_ma']
    acc_replacement = cbp_state['acc_replacement']
    
    # Weights: fc1 is (In, Hidden), fc2 is (Hidden, Out)
    w_in = params['fc1']['kernel']
    w_out = params['fc2']['kernel']
    
    hidden_dim = w_in.shape[1]
    
    # 1. Identify Eligible Features (Mature enough)
    eligible_mask = ages > config.maturity_threshold
    num_eligible = jnp.sum(eligible_mask)
    
    # 2. Calculate Number to Replace
    num_to_replace_float = num_eligible * config.replacement_rate
    new_acc = acc_replacement + num_to_replace_float
    num_to_replace = jnp.floor(new_acc).astype(jnp.int32).squeeze()
    
    # If nothing to replace, return early (functionally)
    def do_replacement(operands):
        params, cbp_state, rng, new_acc = operands
        w_in = params['fc1']['kernel']
        b_in = params['fc1'].get('bias', None) # Handle Optional Bias
        w_out = params['fc2']['kernel']
        ages = cbp_state['ages']
        feature_ma = cbp_state['feature_ma']
        
        # 3. Calculate Utility
        # Utility = Mean(|w_out|) * Mean(|activation|)
        # w_out shape: [Hidden, Out], average over Out (dim 1)
        w_out_mag = jnp.mean(jnp.abs(w_out), axis=1)
        utility = w_out_mag * feature_ma
        
        # Mask out ineligible features by setting utility to infinity
        masked_utility = jnp.where(eligible_mask, utility, jnp.inf)
        
        # 4. Find Indices with Lowest Utility
        # We use negative utility with top_k to find smallest
        _, indices_to_replace = jax.lax.top_k(-masked_utility, num_to_replace)
        
        # Create a mask for replacement
        replace_mask = jax.nn.one_hot(indices_to_replace, hidden_dim).sum(axis=0) > 0.5
        
        # 5. Reinitialize Weights
        # Bound calculation
        gain = calculate_gain('gelu') # Assuming GELU as in setup
        bound = get_layer_bound(w_in.shape[0], config.init_type, gain)
        
        # New Input Weights (Uniform Random)
        new_w_in_vals = jax.random.uniform(rng, w_in.shape, minval=-bound, maxval=bound)
        new_w_in = jnp.where(replace_mask[None, :], new_w_in_vals, w_in)
        
        # New Input Bias (Zero)
        new_b_in = b_in
        if b_in is not None:
            new_b_in = jnp.where(replace_mask, jnp.zeros_like(b_in), b_in)
            
        # New Output Weights (Zero)
        new_w_out = jnp.where(replace_mask[:, None], jnp.zeros_like(w_out), w_out)
        
        # 6. Reset State (Ages, Feature MA)
        new_ages = jnp.where(replace_mask, 0, ages)
        # Note: PyTorch logic doesn't explicitly reset feature_ma in the snippet, 
        # but logic implies new neuron starts fresh.
        # However, keeping old MA might suppress it again immediately if not reset. 
        # Usually reset to 0 or mean. Let's reset to 0 based on age reset.
        # Actually PyTorch code doesn't define log_features reset, but does reset ages.
        # Let's reset MA to allow the new random feature to prove itself.
        new_feature_ma = jnp.where(replace_mask, 0.0, feature_ma) 
        
        # Update structures
        new_params = params.copy()
        new_params['fc1'] = params['fc1'].copy()
        new_params['fc1']['kernel'] = new_w_in
        if b_in is not None: new_params['fc1']['bias'] = new_b_in
        
        new_params['fc2'] = params['fc2'].copy()
        new_params['fc2']['kernel'] = new_w_out
        
        new_cbp_state = cbp_state.copy()
        new_cbp_state['ages'] = new_ages
        new_cbp_state['feature_ma'] = new_feature_ma
        # keep the fractional part
        new_cbp_state['acc_replacement'] = new_acc - num_to_replace 
        
        return new_params, new_cbp_state

    # Logic to skip if num_to_replace < 1
    # JAX control flow requires same return structure
    
    # Branching
    res = jax.lax.cond(
        num_to_replace > 0,
        do_replacement,
        lambda ops: (ops[0], 
                     # Update acc_replacement even if no replacement
                     {**ops[1], 'acc_replacement': ops[3]}, 
                    ),
        (params, cbp_state, rng, new_acc)
    )
    
    return res[0], res[1]


def cbp_reinit_single_expert(
    expert_params: Dict, 
    expert_cbp_state: Dict,
    replacement_rate: float,
    maturity_threshold: int,
    init_type: str,
    rng: jax.Array
) -> Tuple[Dict, Dict]:
    """
    对单个专家的 FeedForward 进行 CBP 重初始化。
    
    Args:
        expert_params: 单个专家的参数 {'fc1': {'kernel': ..., 'bias': ...}, 'fc2': {...}}
        expert_cbp_state: 单个专家的 CBP 状态 {'ages': ..., 'feature_ma': ..., 'acc_replacement': ...}
        replacement_rate: 替换率
        maturity_threshold: 成熟阈值
        init_type: 初始化类型
        rng: 随机数 key
    
    Returns:
        new_params, new_cbp_state
    """
    ages = expert_cbp_state['ages']
    feature_ma = expert_cbp_state['feature_ma']
    acc_replacement = expert_cbp_state['acc_replacement']
    
    w_in = expert_params['fc1']['kernel']
    w_out = expert_params['fc2']['kernel']
    b_in = expert_params['fc1'].get('bias', None)
    
    hidden_dim = w_in.shape[1]
    
    # 1. 找到成熟的特征
    eligible_mask = ages > maturity_threshold
    num_eligible = jnp.sum(eligible_mask)
    
    # 2. 计算需要替换的数量
    num_to_replace_float = num_eligible * replacement_rate
    new_acc = acc_replacement + num_to_replace_float
    num_to_replace = jnp.floor(new_acc).astype(jnp.int32).squeeze()
    
    def do_replacement(operands):
        expert_params, expert_cbp_state, rng, new_acc, eligible_mask = operands
        w_in = expert_params['fc1']['kernel']
        b_in = expert_params['fc1'].get('bias', None)
        w_out = expert_params['fc2']['kernel']
        ages = expert_cbp_state['ages']
        feature_ma = expert_cbp_state['feature_ma']
        hidden_dim = w_in.shape[1]
        
        # 3. 计算效用
        w_out_mag = jnp.mean(jnp.abs(w_out), axis=1)
        utility = w_out_mag * feature_ma
        masked_utility = jnp.where(eligible_mask, utility, jnp.inf)
        
        # 4. 找到效用最低的神经元
        _, indices_to_replace = jax.lax.top_k(-masked_utility, num_to_replace)
        replace_mask = jax.nn.one_hot(indices_to_replace, hidden_dim).sum(axis=0) > 0.5
        
        # 5. 重新初始化权重
        gain = calculate_gain('gelu')
        bound = get_layer_bound(w_in.shape[0], init_type, gain)
        
        new_w_in_vals = jax.random.uniform(rng, w_in.shape, minval=-bound, maxval=bound)
        new_w_in = jnp.where(replace_mask[None, :], new_w_in_vals, w_in)
        
        new_b_in = b_in
        if b_in is not None:
            new_b_in = jnp.where(replace_mask, jnp.zeros_like(b_in), b_in)
        
        new_w_out = jnp.where(replace_mask[:, None], jnp.zeros_like(w_out), w_out)
        
        # 6. 重置状态
        new_ages = jnp.where(replace_mask, 0, ages)
        new_feature_ma = jnp.where(replace_mask, 0.0, feature_ma)
        
        # 更新结构
        new_params = {
            'fc1': {'kernel': new_w_in},
            'fc2': {'kernel': new_w_out}
        }
        if b_in is not None:
            new_params['fc1']['bias'] = new_b_in
        if 'bias' in expert_params['fc2']:
            new_params['fc2']['bias'] = expert_params['fc2']['bias']
        
        new_cbp_state = {
            'ages': new_ages,
            'feature_ma': new_feature_ma,
            'acc_replacement': new_acc - num_to_replace
        }
        
        return new_params, new_cbp_state
    
    def no_replacement(operands):
        expert_params, expert_cbp_state, rng, new_acc, eligible_mask = operands
        new_cbp_state = {**expert_cbp_state, 'acc_replacement': new_acc}
        return expert_params, new_cbp_state
    
    return jax.lax.cond(
        num_to_replace > 0,
        do_replacement,
        no_replacement,
        (expert_params, expert_cbp_state, rng, new_acc, eligible_mask)
    )


def cbp_reinit_all_experts(
    params: Dict,
    cbp_state: Dict,
    num_experts: int,
    replacement_rate: float = 1e-4,
    maturity_threshold: int = 100,
    init_type: str = 'kaiming',
    rng: jax.Array = None
) -> Tuple[Dict, Dict]:
    """
    对模型中所有层的所有专家执行 CBP reinit。
    
    模型参数结构 (ContextTransformer 使用 layers_X):
    - params['layers_X']['moe']['experts']['fc1']['kernel']: (num_experts, in_dim, hidden_dim)
    - params['layers_X']['moe']['experts']['fc2']['kernel']: (num_experts, hidden_dim, out_dim)
    
    CBP 状态结构:
    - cbp_state['layers_X']['moe']['experts']['ages']: (num_experts, hidden_dim)
    - cbp_state['layers_X']['moe']['experts']['feature_ma']: (num_experts, hidden_dim)
    
    Args:
        params: 完整模型参数
        cbp_state: 完整 CBP 状态
        num_experts: 专家数量
        replacement_rate: 替换率
        maturity_threshold: 成熟阈值
        init_type: 初始化类型
        rng: 随机数 key
    
    Returns:
        new_params, new_cbp_state
    """
    if rng is None:
        rng = jax.random.PRNGKey(0)
    
    if cbp_state is None:
        return params, cbp_state
    
    from flax.core.frozen_dict import freeze, unfreeze
    from flax.traverse_util import flatten_dict, unflatten_dict
    
    # 展平参数以便遍历
    params_flat = flatten_dict(unfreeze(params))
    cbp_flat = flatten_dict(unfreeze(cbp_state)) if cbp_state else {}
    
    new_params_flat = dict(params_flat)
    new_cbp_flat = dict(cbp_flat)
    
    # 找到所有包含 'moe' 和 'experts' 的层
    # 参数路径示例: ('layers_0', 'moe', 'experts', 'fc1', 'kernel')
    layer_keys = set()
    for key in params_flat.keys():
        if 'moe' in key and 'experts' in key and 'fc1' in key and 'kernel' in key:
            # 提取层名 (如 'layers_0')
            layer_name = key[0]  # 假设第一个元素是层名
            layer_keys.add(layer_name)
    
    for layer_name in layer_keys:
        # 构建专家参数和 CBP 状态的路径
        expert_fc1_kernel_key = (layer_name, 'moe', 'experts', 'fc1', 'kernel')
        expert_fc1_bias_key = (layer_name, 'moe', 'experts', 'fc1', 'bias')
        expert_fc2_kernel_key = (layer_name, 'moe', 'experts', 'fc2', 'kernel')
        expert_fc2_bias_key = (layer_name, 'moe', 'experts', 'fc2', 'bias')
        
        cbp_ages_key = (layer_name, 'moe', 'experts', 'ages')
        cbp_feature_ma_key = (layer_name, 'moe', 'experts', 'feature_ma')
        cbp_acc_key = (layer_name, 'moe', 'experts', 'acc_replacement')
        
        # 检查是否存在这些键
        if expert_fc1_kernel_key not in params_flat:
            continue
        if cbp_ages_key not in cbp_flat:
            continue
        
        # 获取参数和状态 (shape: num_experts, ...)
        fc1_kernels = params_flat[expert_fc1_kernel_key]  # (num_experts, in, hidden)
        fc2_kernels = params_flat[expert_fc2_kernel_key]  # (num_experts, hidden, out)
        fc1_biases = params_flat.get(expert_fc1_bias_key, None)  # (num_experts, hidden) or None
        
        ages_all = cbp_flat[cbp_ages_key]  # (num_experts, hidden)
        feature_ma_all = cbp_flat[cbp_feature_ma_key]  # (num_experts, hidden)
        acc_all = cbp_flat[cbp_acc_key]  # (num_experts, 1)
        
        # 对每个专家单独执行 reinit (使用 Python 循环，因为 lax.scan 对 dict 不友好)
        new_fc1_kernels_list = []
        new_fc2_kernels_list = []
        new_fc1_biases_list = [] if fc1_biases is not None else None
        new_ages_list = []
        new_feature_ma_list = []
        new_acc_list = []
        
        for expert_idx in range(num_experts):
            rng, sub_rng = jax.random.split(rng)
            
            # 提取单个专家的参数
            expert_params = {
                'fc1': {'kernel': fc1_kernels[expert_idx]},
                'fc2': {'kernel': fc2_kernels[expert_idx]}
            }
            if fc1_biases is not None:
                expert_params['fc1']['bias'] = fc1_biases[expert_idx]
            
            expert_cbp = {
                'ages': ages_all[expert_idx],
                'feature_ma': feature_ma_all[expert_idx],
                'acc_replacement': acc_all[expert_idx]
            }
            
            # 执行单个专家的 reinit
            new_expert_params, new_expert_cbp = cbp_reinit_single_expert(
                expert_params, expert_cbp,
                replacement_rate, maturity_threshold, init_type,
                sub_rng
            )
            
            new_fc1_kernels_list.append(new_expert_params['fc1']['kernel'])
            new_fc2_kernels_list.append(new_expert_params['fc2']['kernel'])
            if fc1_biases is not None:
                new_fc1_biases_list.append(new_expert_params['fc1']['bias'])
            new_ages_list.append(new_expert_cbp['ages'])
            new_feature_ma_list.append(new_expert_cbp['feature_ma'])
            new_acc_list.append(new_expert_cbp['acc_replacement'])
        
        # 重新堆叠结果
        new_params_flat[expert_fc1_kernel_key] = jnp.stack(new_fc1_kernels_list, axis=0)
        new_params_flat[expert_fc2_kernel_key] = jnp.stack(new_fc2_kernels_list, axis=0)
        if fc1_biases is not None:
            new_params_flat[expert_fc1_bias_key] = jnp.stack(new_fc1_biases_list, axis=0)
        
        new_cbp_flat[cbp_ages_key] = jnp.stack(new_ages_list, axis=0)
        new_cbp_flat[cbp_feature_ma_key] = jnp.stack(new_feature_ma_list, axis=0)
        new_cbp_flat[cbp_acc_key] = jnp.stack(new_acc_list, axis=0)
    
    # 重构嵌套字典
    new_params = freeze(unflatten_dict(new_params_flat))
    new_cbp_state = freeze(unflatten_dict(new_cbp_flat)) if new_cbp_flat else None
    
    return new_params, new_cbp_state


# --- Remaining Switch Transformer Components (Unchanged mostly) ---

class SwitchGate(nn.Module):
    """SwitchGate for MoE in JAX"""
    num_experts: int
    capacity_factor: float = 1.0
    
    def setup(self):
        self.fc = nn.Dense(self.num_experts)

    def __call__(self, x: jax.Array, use_aux_loss=False):
        x = self.fc(x)
        gate_scores = nn.softmax(x, axis=-1)
        top_k_value, top_k_indices = jax.lax.top_k(gate_scores, k=2)

        mask = jax.nn.one_hot(top_k_indices, self.num_experts, dtype=gate_scores.dtype)
        mask = jnp.sum(mask, axis=-2) 
        masked_gate_scores = gate_scores * mask

        capacity = int(self.capacity_factor * (x.shape[0] * x.shape[1]) / self.num_experts)        
        denominators = (masked_gate_scores.sum(-1, keepdims=True) + 1e-6)
        gate_scores = (masked_gate_scores / denominators)

        if use_aux_loss:
            aux_loss = self._compute_aux_loss(x, masked_gate_scores, top_k_indices)
            return gate_scores, aux_loss, top_k_indices

        return gate_scores, None, top_k_indices 

    def _compute_aux_loss(self, gate_logits, masked_gate_scores, top_k_indices):
        B, L, E = gate_logits.shape
        topk = top_k_indices.shape[-1]
        
        gate_logits = gate_logits.reshape(B * L, E)
        masked_gate_scores = masked_gate_scores.reshape(B * L, E)
        top_k_indices = top_k_indices.reshape(B * L * topk)
        
        tokens_per_expert = jnp.bincount(top_k_indices, length=self.num_experts)
        importance_per_expert = jnp.sum(masked_gate_scores, axis=0)
        
        load_loss = jnp.var(tokens_per_expert.astype(jnp.float32)) / (jnp.mean(tokens_per_expert.astype(jnp.float32))**2 + 1e-6)
        importance_loss = jnp.var(importance_per_expert) / (jnp.mean(importance_per_expert)**2 + 1e-6)

        aux_loss = self.num_experts * (load_loss + importance_loss) / 2.0
        return aux_loss

class SwitchMoE(nn.Module):
    """Switched Mixture of Experts layer"""
    dim: int 
    hidden_dim: int
    num_experts: int
    capacity_factor: float = 1.0
    mult: int = 4
    use_aux_loss: bool = True
    dropout: float = 0.05
    
    def setup(self):
        # NOTE: Updated to use CBP FeedForward
        self.experts = nn.vmap(
            FeedForward,
            variable_axes={"params": 0, "intermediates": 1, "cbp": 0}, # Add 'cbp' collection to vmap
            split_rngs={"params": True, "dropout": True},
            in_axes=(None, None), 
            out_axes=-2,
            axis_size=self.num_experts,
        )(
            dim=self.dim,
            mult=self.mult,
            dropout=self.dropout,
            # Pass CBP params if needed, or stick to defaults in class
        )
        
        self.gate = SwitchGate(
            num_experts=self.num_experts,
            capacity_factor=self.capacity_factor
        )
    
    def __call__(self, x: jax.Array, use_aux_loss: bool = False, deterministic: bool = True):
        gate_scores, loss, top_k_indices = self.gate(x, use_aux_loss=use_aux_loss) 
        
        # Calls FeedForward.__call__, which updates 'cbp' state if mutable
        expert_outputs = self.experts(x, deterministic) 

        gate_scores = jnp.where(jnp.isnan(gate_scores), 0.0, gate_scores)
        expert_outputs = jnp.where(jnp.isnan(expert_outputs), 0.0, expert_outputs)

        gate_scores_expanded = jnp.expand_dims(gate_scores, axis=-1) 
        moe_output = jnp.sum(gate_scores_expanded * expert_outputs, axis=-2) 

        top_k_probs = jnp.take_along_axis(gate_scores, top_k_indices, axis=-1)
        
        return moe_output, loss, top_k_indices, top_k_probs

class CBPSwitchTransformerBlock(nn.Module):
    config: CBPSwitchTransformerBlockConfig
    head_dim : int = 128
    def setup(self):
        if self.config.capacity_factor is None:
            self.config.capacity_factor = 1.0

        self.attention = nn.MultiHeadAttention(
            num_heads=self.config.num_heads,
            qkv_features=self.config.dim,
            out_features=self.config.dim,
            kernel_init=nn.initializers.he_normal(),
            bias_init=nn.initializers.zeros,
            use_bias=True,
        )
        
        self.moe = SwitchMoE(
            dim=self.config.dim,
            hidden_dim=self.config.dim * self.config.mult,
            num_experts=self.config.num_experts
        )
        self.norm1 = nn.LayerNorm()
        self.norm2 = nn.LayerNorm()

    def __call__(self, x: jax.Array, deterministic: bool = True, use_aux_loss: bool = False):
        normed_x = self.norm1(x)
        if self.config.causal:
            causal_mask = nn.make_causal_mask(x[:, :, 0])
            attn_output = self.attention(normed_x, mask=causal_mask, deterministic=deterministic)
        else:
            attn_output = self.attention(normed_x, deterministic=deterministic)
        
        x = x + attn_output
        
        normed_x = self.norm2(x)
        moe_output, aux_loss, expert_assignments, expert_probs = self.moe(normed_x, use_aux_loss=use_aux_loss, deterministic=deterministic)
        
        x = x + moe_output
        return x, aux_loss, expert_assignments, expert_probs

class WrapperSwitchTransformer(nn.Module):
    config: WrapperSwitchTransformerConfig
    head_dim: int
    head_kernel_init: Callable | None = None
    head_bias_init: Callable | None = None
    activate_last: bool = False
    use_layer_norm: bool = True
    activation_fn: Callable[[jax.typing.ArrayLike], jax.Array] = jax.nn.gelu

    def setup(self):
        self.embed = nn.Dense(
            self.config.hidden_dim,
            kernel_init=nn.initializers.he_normal(),
            bias_init=nn.initializers.zeros,
            use_bias=True,
        )
        self.layers = [
            SwitchTransformerBlock(
                SwitchTransformerBlockConfig(dim=self.config.hidden_dim)
            ) for _ in range(self.config.block_depth)
        ]
        self.layer_norm = nn.LayerNorm()

    def __call__(self, x: jax.Array):
        x = self.embed(x)
        for layer in self.layers:
            # Note: During training, ensure mutable=['cbp'] is passed to apply
            x, _ = layer(x, deterministic=True, use_aux_loss=False)
        if self.use_layer_norm:
            x = self.layer_norm(x)
        last_out = nn.Dense(
            self.head_dim,
            name=f"layer_{self.depth if hasattr(self, 'depth') else 'out'}", # Fixed small potential bug
            kernel_init=self.head_kernel_init or nn.initializers.he_normal(),
            bias_init=self.head_bias_init or nn.initializers.zeros,
            use_bias=True,
        )(x)
        if self.activate_last:
            last_out = self.activation_fn(last_out)
        return last_out