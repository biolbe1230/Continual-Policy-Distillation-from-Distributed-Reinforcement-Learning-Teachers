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
from metaworld_algorithms.cpd_test_teachers import TestRun
from metaworld_algorithms.rl.algorithms import CPDConfig, TEConfig
from metaworld_algorithms.config.rl import KickstartConfig

try:
    from examples.long_cpd.teachers_config import worker_configs
except ModuleNotFoundError:
    from teachers_config import worker_configs

@dataclass(frozen=True)
class Args:
    seed: int = 18
    track: bool = True
    wandb_project: str | None = None
    wandb_entity: str | None = None
    data_dir: Path = Path("./run_results")
    teacher_dir: Path = Path("/data/models/hqj/metaworld/teachers")

def main() -> None:
    args = tyro.cli(Args)
    
    run = TestRun(
        run_name="teacher_test_0627",
        seed=args.seed,
        data_dir=args.data_dir,
        teacher_dir=args.teacher_dir,
        mt25_only=False,
        rounds = 7,
        env=MetaworldConfig(
            env_id="MT50",
            terminate_on_success=True,
            use_one_hot=False,
        ),
        load_task_embedder=True,
        use_te = True,
        task_embedding_config = TEConfig(
            learning_rate=5e-5,
            obs_dim = 39,
            seq_len = 500,
            act_dim = 4,
            temperature= 0.1,
            batch_size= 16,
            policy_config=TaskEmbedderConfig(
                embedding_dim=16,
                network_config=SwitchTransformerBlockConfig(dim=128, use_aux_loss=True, causal= False, layer_norm_exp=False),
                block_depth=2,
            ),
        ),
        central_algorithm_config = CPDConfig(
            num_tasks=1,
            learning_rate=1e-4,
            distill_loss = "pureMSE",
            policy_config=SeqTransformerPolicyConfig(
                network_config=SwitchTransformerBlockConfig(
                    dim=256, use_aux_loss=True, 
                    num_experts=8,causal= True, 
                    mult=4, layer_norm_exp=False
                ),
                block_depth=4,
                use_tanh = False,
            ),
            hidden_size= 256,
            distill_num_epochs = 3,
            seq_len = 20,
            test_envs = 50,
            use_one_hot = False,
            use_action =False,
            use_demo = False,
            use_trac = False,
            use_te = True,
            use_tanh = False,
            moe_vis = False,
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
            use_sync_wandb=True,
            kickstart_config=KickstartConfig(
                aneal_kl=False,
                ks_steps=10000, 
                ks_weight=0.5,
                ks_loss_method="KL"  # MSE or KL
            ),
        ),
        teacher_configs=worker_configs,
        load_pretrained=False,
        load_cm_path="first_stage_cm",
        distill_batch_size=128,
        num_steps=2048*16,
        # ewc params
        use_ewc=False,
        ewc_lambda=10000,
        num_fisher_samples=1000,
        # replay params
        use_replay=True,
        replay_lambda=2.0,
        # test save video
        test_save_video=True,
        test_video_path="./logs/videos"
    )


    if args.track:
        assert args.wandb_project is not None and args.wandb_entity is not None
        run.enable_wandb(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=run,
            resume="allow",
        )

    run.test_teachers()

if __name__ == "__main__":
    main()
