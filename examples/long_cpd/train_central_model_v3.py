import multiprocessing as mp

mp.set_start_method("spawn", force=True)

from dataclasses import dataclass
from pathlib import Path
import tyro

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    SeqTransformerPolicyConfig,
)
from metaworld_algorithms.config.nn import VanillaNetworkConfig, SwitchTransformerBlockConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import CPDConfig, WorkerPPOConfig
from metaworld_algorithms.train_student_v2 import Run
from metaworld_algorithms.config.rl import KickstartConfig

try:
    from examples.long_cpd.teachers_config import worker_configs
except ModuleNotFoundError:
    from teachers_config import worker_configs


@dataclass(frozen=True)
class Args:
    seed: int = 42
    run_name: str = "mt40_cpd_er_v2"
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    data_dir: Path = Path("./run_results")
    teacher_dir: Path = Path("/data/models/hqj/metaworld/teachers")
    resume: bool = False
    resume_stage: int | None = None
    resume_load_cka_state: bool = True
    max_collect_devices: int = 4
    collect_workers_per_device: int = 25
    train: bool = False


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
        central_algorithm_config=CPDConfig(
            num_tasks=1,
            learning_rate=1e-5,
            distill_loss="MSE",
            policy_config=SeqTransformerPolicyConfig(
                network_config=SwitchTransformerBlockConfig(
                    dim=256,           # 需要与 central_algorithm 的 hidden_size 保持一致
                    use_aux_loss=True, # 开启 MoE load-balance 辅助损失
                    num_experts=16,
                    causal=True,
                    mult=4,
                    layer_norm_exp=False,
                ),
                block_depth=1,
                use_tanh=False,
            ),
            hidden_size=256,
            use_tanh=False,
            moe_vis=True,
            # CPD+ER 的关键保护项：replay 样本上的梯度作为旧知识方向，
            # 当前样本梯度若与其冲突则做正交投影，降低灾难性遗忘。
            orthogonal_grad_projection=True,
            orthogonal_grad_projection_scope="moe",
            # Router replay loss 不需要显式 task-aware 输入；train_student_v2
            # 会在 episode 进入统一 replay buffer 前记录该任务当时最常用的
            # experts，后续 replay 样本倾向继续流经这些旧专家。
            router_replay_loss_coef=0.1,
            router_replay_experts_per_task=2,
            # 原始 Switch aux loss 的数值远大于 MSE，过强时会主导优化；
            # v3 只保留很弱的 load-balance 信号，主要依赖下面两个 router
            # regularizer 来做专家均衡和任务分化。
            aux_loss_coef=1e-3,
            aux_loss_min_coef=0.0,
            aux_loss_decay_per_1000_steps=0.0,
            # 原始 Switch aux loss 主要约束 top-k 后的 load/importance。
            # 这里额外对 top-k 前的完整 router_probs 做全专家均衡，使未被
            # 选中的专家也能获得梯度信号。
            router_full_balance_loss_coef=0.01,
            # 仅在 loss 统计中使用 task_id，不把 task_id 作为 policy 输入。
            # 该项鼓励同一任务的 router 分布更集中、不同任务之间更分散。
            router_task_specialization_loss_coef=0.05,
            router_task_specialization_num_tasks=40,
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
        # epoch-based distillation config
        # v2 不再固定 distill_total_steps，而是每个 stage 对合并后的
        # current+replay 数据集完整训练 distill_num_epochs 轮。CPD 内部会
        # 按数据集大小和有效 global batch 自动计算 update 步数，并在每个
        # epoch 结束时记录 loss/吞吐/epoch 时间。
        # 1000 epochs with 100k current samples and batch=1024*10 gives
        # about 10000 updates on stage 1, matching train_central_model_v1's
        # initial optimization strength while still letting later stages grow
        # with dataset size.
        distill_batch_size=1024*16,
        distill_num_epochs=1000,
        save_frequency=1000 // 4,
        eval_num_episodes=20,
        eval_terminate_on_success=False,
        num_steps=500 * 200,
        max_collect_devices=args.max_collect_devices,
        collect_workers_per_device=args.collect_workers_per_device,
        # replay(ER) config
        # 每个 stage 仍只抽取当前轨迹 episode 的 5% 进入 replay buffer；
        # 但 v2 使用统一固定容量 buffer，并在训练合并时限制 replay 数据
        # 最高占比为 replay_threshold。0.5 表示 current 数据至少占 50%。
        use_replay=True,
        replay_ratio=0.05,
        replay_threshold=0.5,
        replay_buffer_capacity_episodes=None, # None 表示按当前 stage 大小和 threshold 自动推断容量
        replay_buffer_replacement="balanced_reservoir", # 按任务均衡配额后在各任务内随机保留 episode
        # expansion config
        use_expand=False,
        num_experts_to_add=1,
        max_experts=40,
        expansion_decision="router_saturation",
        router_saturation_threshold=0.5,
        router_target_bias_boost=0.0,
        router_gate_freeze_warmup_steps=1500,
        # freeze config
        disable_param_freeze=True,
        reset_aux_loss_each_stage=True,
        first_stage_aux_loss_coef=0.0,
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

    if not args.train:
        run.test(
            num_episodes=20,
            poll_interval=30,
            wait_for_training=True,
        )
    else:
        run.start()


if __name__ == "__main__":
    main()
