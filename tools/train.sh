# ENVS
export WANDB_API_KEY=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
export CODEX_API_KEY=sk-c139d61ea59f45d8a03a1814cc43ca39


root_dir=./run_results
exec 2>&1

# CUDA_VISIBLE_DEVICES=3 PYTHONWARNINGS="ignore::UserWarning" \
# python examples/long_cpd/train_te.py \
#     --wandb_project cpd_metaworld \
#     --wandb_entity CPD-VLA\
#     --seed 42 \
#     --run_name mt50_te_by_teacher \
#     --data_dir ${root_dir} \
#     --teacher_dir /data/models/hqj/metaworld/teachers \
#     --track

CUDA_VISIBLE_DEVICES=0 PYTHONWARNINGS="ignore::UserWarning" \
python examples/long_cpd/train_central_model_v2.py \
    --wandb_project cpd_metaworld \
    --wandb_entity CPD-VLA\
    --seed 42 \
    --run_name CKACPD_mt40_1 \
    --data_dir ${root_dir} \
    --teacher_dir /data/models/hqj/metaworld/teachers \
    --te_dir ${root_dir}/mt50_te_by_teacher \
    --track
    # --resume --resume_stage 1 \

# CUDA_VISIBLE_DEVICES=6 PYTHONWARNINGS="ignore::UserWarning" \
# python examples/long_cpd/train_on_policy.py \
#     --wandb_project cpd_metaworld \
#     --wandb_entity CPD-VLA\
#     --seed 24 \
#     --run_name mt45_cpd_dagger_moe \
#     --data_dir ${root_dir} \
#     --teacher_dir /data/models/hqj/metaworld/teachers \
#     --track
