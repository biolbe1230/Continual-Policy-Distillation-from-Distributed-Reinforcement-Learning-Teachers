# ENVS
export WANDB_API_KEY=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
export CODEX_API_KEY=sk-c139d61ea59f45d8a03a1814cc43ca39


root_dir=./run_results

# log file
log_file=./logs/$(date +"%m%d")_$(date +"%H%M%S").log
# exec &> >(tee -a "$log_file")   # Train/Test
exec 2>&1                 # Debug

# CUDA_VISIBLE_DEVICES=3 PYTHONWARNINGS="ignore::UserWarning" \
# python examples/long_cpd/train_te.py \
#     --wandb_project cpd_metaworld \
#     --wandb_entity CPD-VLA\
#     --seed 42 \
#     --run_name mt50_te_by_teacher \
#     --data_dir ${root_dir} \
#     --teacher_dir /data/models/hqj/metaworld/teachers \
#     --track

# CUDA_VISIBLE_DEVICES=1 PYTHONWARNINGS="ignore::UserWarning" \
# python examples/long_cpd/train_central_model.py \
#     --wandb_project cpd_metaworld \
#     --wandb_entity CPD-VLA\
#     --seed 42 \
#     --run_name mt45_cpd_no_onehot_42 \
#     --data_dir ${root_dir} \
#     --teacher_dir /data/models/hqj/metaworld/teachers \
#     --te_dir ${root_dir}/mt50_te_by_teacher \
#     --track

CUDA_VISIBLE_DEVICES=6 PYTHONWARNINGS="ignore::UserWarning" \
python examples/long_cpd/train_on_policy.py \
    --wandb_project cpd_metaworld \
    --wandb_entity CPD-VLA\
    --seed 24 \
    --run_name mt45_cpd_dagger \
    --data_dir ${root_dir} \
    --teacher_dir /data/models/hqj/metaworld/teachers \
    --te_dir ${root_dir}/mt50_te_by_teacher \
    --track
