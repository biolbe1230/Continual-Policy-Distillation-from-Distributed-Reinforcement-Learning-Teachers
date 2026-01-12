# CUDA_VISIBLE_DEVICES=0  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9  PYTHONWARNINGS="ignore::UserWarning" \
# python examples/multi_task/ppo_mt25_distribute.py \
#     --wandb_project metaworld \
#     --wandb_entity biolbe041230-zhejiang-university\
#     --seed 42 \
#     --data_dir ./run_results

# CUDA_VISIBLE_DEVICES=3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.6  PYTHONWARNINGS="ignore::UserWarning" \
# python examples/multi_task/ppo_mt10_ks.py \
#     --wandb_project metaworld \
#     --wandb_entity biolbe041230-zhejiang-university\
#     --seed 42 \
#     --data_dir ./run_results


# CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95  PYTHONWARNINGS="ignore::UserWarning" \
# python examples/multi_task/dtkw_distill_mt10_lyx2.py \
#     --wandb_project metaworld \
#     --wandb_entity biolbe041230-zhejiang-university\
#     --seed 32 \
#     --data_dir ./run_results


# # MT25 CL(on gpu15)
# CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.7 PYTHONWARNINGS="ignore::UserWarning" \
# python examples/multi_task/dtkw_ablation_cfg.py \
#     --wandb_project metaworld \
#     --wandb_entity biolbe041230-zhejiang-university\
#     --seed 40 \
#     --data_dir ./run_results

# Ablation test
CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_MEM_FRACTION=0.7 PYTHONWARNINGS="ignore::UserWarning" \
python examples/multi_task/dtkw_ablation_cfg.py \
    --wandb_project metaworld \
    --wandb_entity biolbe041230-zhejiang-university\
    --seed 40 \
    --data_dir ./run_results
