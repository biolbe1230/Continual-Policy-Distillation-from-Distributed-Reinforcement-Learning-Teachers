# CUDA_VISIBLE_DEVICES=2  XLA_PYTHON_CLIENT_MEM_FRACTION=0.5  PYTHONWARNINGS="ignore::UserWarning" \
# python examples/multi_task/ppo_mt25_distribute.py \
#     --wandb_project metaworld \
#     --wandb_entity biolbe041230-zhejiang-university\
#     --seed 42 \
#     --data_dir ./run_results

# CUDA_VISIBLE_DEVICES=2  XLA_PYTHON_CLIENT_MEM_FRACTION=0.5  PYTHONWARNINGS="ignore::UserWarning" \
# python examples/multi_task/ppo_mt25_distribute.py \
#     --no-track \
#     --seed 42 \
#     --data_dir ./run_results

# CUDA_VISIBLE_DEVICES=3  XLA_PYTHON_CLIENT_MEM_FRACTION=0.5  PYTHONWARNINGS="ignore::UserWarning" \
# python examples/multi_task/ppo_mt25_distribute.py \
#     --wandb_project metaworld \
#     --wandb_entity biolbe041230-zhejiang-university\
#     --seed 42 \
#     --data_dir ./run_results

git add -A
git commit -m "auto: $(date +'%F %T') update"

CUDA_VISIBLE_DEVICES=4 XLA_PYTHON_CLIENT_PREALLOCATE=false  PYTHONWARNINGS="ignore::UserWarning" \
python examples/multi_task/dtkw_distill_mt10_lyx_copy.py \
    --wandb_project metaworld \
    --wandb_entity biolbe041230-zhejiang-university\
    --seed 42 \
    --data_dir ./run_results
