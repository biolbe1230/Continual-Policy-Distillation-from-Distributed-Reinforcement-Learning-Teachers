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
from metaworld_algorithms.config.rl import KickstartConfig, OnPolicyTrainingConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import WorkerPPOConfig
from metaworld_algorithms.rl.algorithms import CPDConfig, TEConfig

from metaworld_algorithms.train_task_embedder import Run

try:
    from examples.long_cpd.teachers_config import worker_configs
except ModuleNotFoundError:
    from teachers_config import worker_configs


@dataclass(frozen=True)
class Args:
    seed: int = 42
    run_name: str = "mt50_te_by_expert"
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    data_dir: Path = Path("./run_results")
    teacher_dir: Path = Path("/data/models/hqj/metaworld/teachers")


def main() -> None:
    args = tyro.cli(Args)
    
    run = Run(
        run_name=args.run_name,
        seed=args.seed,
        data_dir=args.data_dir,
        teacher_dir=args.teacher_dir,
        env=MetaworldConfig(
            env_id="MT50",
            terminate_on_success=True,
            use_one_hot=False,
        ),
        test_worker_config = WorkerPPOConfig(
            num_tasks=10,
            gamma=0.99,
            policy_config=ContinuousActionPolicyConfig(
                network_config=VanillaNetworkConfig(
                    optimizer=OptimizerConfig(lr=3e-4, max_grad_norm=1.0),
                ),
                squash_tanh=False,
            ),
            vf_config=None,
            baseline_type="linear",
            num_epochs=16,
            num_gradient_steps=32,
            gae_lambda=0.97,
            target_kl=None,
            clip_vf_loss=False,
            normalize_advantages=False,
            use_kickstart=False,
            use_sync_wandb=False,
            use_expert_policy=False,   # 是否使用专家策略进行评估
        ),
        teacher_configs=worker_configs,
        task_embedding_config = TEConfig(
            learning_rate=5e-5,
            obs_dim = 39,
            seq_len = 256,
            act_dim = 4,
            temperature= 0.1,
            batch_size= 16,
            policy_config=TaskEmbedderConfig(
                embedding_dim=128,      # TE输出层
                hidden_dim=256,         # 特征嵌入层，需要与layers的dim保持一致
                network_config=SwitchTransformerBlockConfig(dim=256, use_aux_loss=False, causal= False, layer_norm_exp=False),
                block_depth=2,
            ),
        ),
        num_steps=2048*16,  # 2048*16
        rounds=4,
        load_task_embedder=False,
        load_te_path="task_embed",
    )

    if args.track:
        assert args.wandb_project is not None and args.wandb_entity is not None
        run.enable_wandb(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=run,
            resume="allow",
        )

    run.start()
    # run.test()

if __name__ == "__main__":
    main()
