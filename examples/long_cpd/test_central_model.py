import multiprocessing as mp

# 这句是关键。它必须在任何可能初始化CUDA的库（如JAX）被导入之前调用。
# 它告诉 multiprocessing 使用一种对CUDA更友好的方式来创建新进程。
mp.set_start_method("spawn", force=True)

from dataclasses import dataclass
from pathlib import Path
import tyro

from metaworld_algorithms.config.networks import ContinuousActionPolicyConfig,TaskEmbedderConfig
from metaworld_algorithms.config.nn import VanillaNetworkConfig, SwitchTransformerBlockConfig, DT_BlockConfig
from metaworld_algorithms.config.networks import DistillTransformerPolicyConfig, ContinuousActionPolicyConfig, SeqTransformerPolicyConfig, ContextTransformerConfig, DecisionTransformerConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.rl import OnPolicyTrainingConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import WorkerPPOConfig
from metaworld_algorithms.test_student import Run
from metaworld_algorithms.rl.algorithms import CPDConfig, TEConfig
from metaworld_algorithms.config.rl import KickstartConfig

@dataclass(frozen=True)
class Args:
    seed: int = 18
    data_dir: Path = Path("./run_results")
    run_name: str = "mt50_central_model"


def main() -> None:
    args = tyro.cli(Args)
    
    run = Run(
        run_name=args.run_name,
        seed=args.seed,
        data_dir=args.data_dir,
        env=MetaworldConfig(
            env_id="MT50",
            terminate_on_success=True,
            use_one_hot=False,
        ),
        use_te = True,
        central_algorithm_config = CPDConfig(
            num_tasks=1,
            learning_rate=1e-4,
            distill_loss = "pureMSE",
            policy_config=SeqTransformerPolicyConfig(
                network_config=SwitchTransformerBlockConfig(
                    dim=256,           # 需要与central_algorithm的hidden_size保持一致
                    use_aux_loss=True, 
                    num_experts=8,causal= True, 
                    mult=4, layer_norm_exp=False
                ),
                block_depth=4,
                use_tanh = False,
            ),
            hidden_size=256,
            distill_num_epochs=3,
            seq_len=1,
            test_envs=45,
            use_action =False,
            use_demo = False,
            use_te = True,
            te_len=128,
            use_task_one_hot=False,
            task_one_hot_dim=0,
            use_tanh = False,
            moe_vis = False,
        ),
        load_cm_path="stage_9_best_ckpt",
        # expand experts config
        use_expand=True,
        num_experts_to_add=2,
        # test config
        num_episodes=50,
        completed_stages=9,
        test_save_video=True,
        camera_name="corner2", # one of: ['corner', 'corner2', 'corner3', 'corner4', 'topview', 'behindGripper', 'gripperPOV']
        test_task_mixture="stage9"
    )

    run.start()


if __name__ == "__main__":
    main()
