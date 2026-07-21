import multiprocessing as mp

mp.set_start_method("spawn", force=True)

from dataclasses import dataclass
from pathlib import Path
import tyro

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    SeqTransformerPolicyConfig,
    TaskEmbedderConfig,
)
from metaworld_algorithms.config.nn import VanillaNetworkConfig, SwitchTransformerBlockConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import CKACPDConfig, TEConfig, WorkerPPOConfig
from metaworld_algorithms.config.rl import KickstartConfig
from metaworld_algorithms.train_student import Run

try:
    from examples.long_cpd.teachers_config import worker_configs
except ModuleNotFoundError:
    from teachers_config import worker_configs


@dataclass(frozen=True)
class Args:
    seed: int = 42
    run_name: str = "mt40_cka_cpd"
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    data_dir: Path = Path("./run_results")
    teacher_dir: Path = Path("/data/models/hqj/metaworld/teachers")
    te_dir: Path = Path("./run_results/mt50_te")
    resume: bool = False
    resume_stage: int | None = None
    resume_load_cka_state: bool = True
    max_collect_devices: int = 2
    collect_workers_per_device: int = 8


def main() -> None:
    args = tyro.cli(Args)

    run = Run(
        run_name=f"{args.run_name}",
        seed=args.seed,
        data_dir=args.data_dir,
        teacher_dir=args.teacher_dir,
        te_dir=args.te_dir,
        env=MetaworldConfig(
            env_id="MT50",
            terminate_on_success=True,
            use_one_hot=False,
        ),
        use_te=False,
        load_task_embedder=True,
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
        central_algorithm_config=CKACPDConfig(
            num_tasks=1,
            learning_rate=1e-5,
            cka_learning_rate=1e-5,
            distill_loss="MSE",
            policy_config=SeqTransformerPolicyConfig(
                network_config=SwitchTransformerBlockConfig(
                    dim=256,           # 需要与central_algorithm的hidden_size保持一致
                    use_aux_loss=True, 
                    num_experts=16,causal= True,
                    mult=4, layer_norm_exp=False
                ),
                block_depth=3,
                use_tanh = False,
            ),
            hidden_size=256,
            distill_num_epochs=3,
            test_envs=40,
            use_te=False,
            te_len=128,
            use_task_one_hot=False,
            task_one_hot_dim=40,
            use_tanh=False,
            moe_vis=True,
            # CKA config
            use_cka=True,
            cka_orthogonal_coef=1e-3,
            cka_vector_norm_coef=1e-5,
            cka_max_pool_size=40,
            cka_merge_threshold=0.98,
        ),
        test_worker_config=WorkerPPOConfig(
            num_tasks=1,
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
                ks_loss_method="KL",
            ),
            use_expert_policy=False,
        ),
        teacher_configs=worker_configs,
        load_pretrained=False,
        load_cm_path="first_stage_cm",
        # training config
        distill_batch_size=1024,
        distill_total_steps=3000,
        log_frequency=200,
        eval_frequency=3000//4,
        eval_num_episodes=10,
        train_eval_num_episodes=5,
        stage_transfer_eval_num_episodes=5,
        stage_transfer_record_expert_assignments=False,
        eval_terminate_on_success=True,
        num_steps=60000,
        max_collect_devices=args.max_collect_devices,
        collect_workers_per_device=args.collect_workers_per_device,
        # replay(ER) config
        use_replay=True,
        replay_ratio=0.05,
        replay_merge_ratio=1.0,
        # expand experts config. NOTE:(unabled in CKA)
        use_expand=False,
        num_experts_to_add=0,
        max_experts=16,
        # freeze config. NOTE:(unabled in CKA)
        disable_param_freeze=True,
        plateau_threshold=0.0,
        plateau_patience=3,
        # resume config
        resume=args.resume,
        resume_stage=args.resume_stage,
        resume_load_cka_state=args.resume_load_cka_state,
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


if __name__ == "__main__":
    main()
