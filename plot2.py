import os

# ==========================================
# 1. 显存控制 (关键步骤)
# 必须在 import jax 之前设置！
# .80 表示预分配并锁定 80% 的 GPU 总显存
# ==========================================
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '.81'

# 如果你的机器有多张卡，可以通过这个指定可见的 GPU，例如 '0'
os.environ['CUDA_VISIBLE_DEVICES'] = '6' 

import jax
import jax.numpy as jnp
import time
import argparse

def jax_stress_test(util_ratio=0.84):
    # 检查设备
    devices = jax.devices()
    print(f"检测到 JAX 设备: {devices}")
    if len(devices) == 0 or devices[0].platform != 'gpu':
        print("⚠️ 未检测到 GPU，脚本将运行在 CPU 上，无法占用显存。")
        return

    print(f"✅ 显存已锁定: 84% (由 XLA_PYTHON_CLIENT_MEM_FRACTION 控制)")
    print(f"🚀 开始计算循环，目标 GPU 利用率: {util_ratio*100}%")
    
    # --- 准备计算数据 ---
    # 创建两个中等大小的矩阵用于反复相乘
    # 尺寸过大会导致单次计算时间太长，利用率曲线锯齿严重
    # 尺寸过小会导致 Python 循环开销占比过大，利用率上不去
    N = 4096 
    key = jax.random.PRNGKey(0)
    # 使用 split 生成随机数，避免重复
    k1, k2 = jax.random.split(key)
    a = jax.random.normal(k1, (N, N), dtype=jnp.float32)
    b = jax.random.normal(k2, (N, N), dtype=jnp.float32)

    # --- 定义计算图 (JIT编译) ---
    # 使用 @jax.jit 极大幅度提高执行效率，让 GPU 真正忙起来
    @jax.jit
    def heavy_compute(x, y):
        # 增加单次 Kernel 的计算密度
        # 连续做多次矩阵乘法，减少 Python 与 GPU 的交互频率
        res = x
        for _ in range(50): 
            res = res @ y
            # 为了防止数值溢出或下溢导致计算变快/无效，可以加个归一化(可选)
            # res = res / (jnp.linalg.norm(res) + 1e-6) 
        return res

    # --- 预热 (Warmup) ---
    # 第一遍运行会触发 JIT 编译，时间会很长，不计入统计
    print("正在 JIT 编译和预热...")
    _ = heavy_compute(a, b).block_until_ready()
    print("预热完成，循环开始 (按 Ctrl+C 停止)...")

    try:
        while True:
            start_time = time.time()
            
            # 1. 提交计算任务
            # 2. block_until_ready() 强制等待 GPU 执行完毕
            #    这是 JAX 中测量真实 GPU 耗时的关键
            res = heavy_compute(a, b).block_until_ready()
            
            work_time = time.time() - start_time
            
            # 计算休眠时间
            # 公式: work_time / (work_time + sleep_time) = util_ratio
            if util_ratio < 1.0:
                sleep_time = work_time * ((1.0 / util_ratio) - 1.0)
                # 避免 sleep 时间为负或极小
                if sleep_time > 0:
                    time.sleep(sleep_time)
            
    except KeyboardInterrupt:
        print("\n🛑 停止脚本。")

if __name__ == "__main__":
    # 你可以在这里调整利用率目标，例如 0.5 或 0.9
    jax_stress_test(util_ratio=0.8)