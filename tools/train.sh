# ENVS
export WANDB_API_KEY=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
export CODEX_API_KEY=sk-c139d61ea59f45d8a03a1814cc43ca39


root_dir=./run_results
exec 2>&1

CUDA_VISIBLE_DEVICES=2,3 PYTHONWARNINGS="ignore::UserWarning" \
python examples/long_cpd/train_central_model_v3.py \
    --wandb_project cpd_metaworld \
    --wandb_entity CPD-VLA\
    --seed 42 \
    --run_name cpd-er2 \
    --data_dir ${root_dir} \
    --teacher_dir /data/models/hqj/metaworld/teachers \
    --train --track \
    # --resume --resume_stage 2 \

# CUDA_VISIBLE_DEVICES=0 PYTHONWARNINGS="ignore::UserWarning" \
# python examples/long_cpd/train_central_model_v3.py \
#     --wandb_project cpd_metaworld \
#     --wandb_entity CPD-VLA\
#     --seed 42 \
#     --run_name BRMoE_CPD_1 \
#     --data_dir ${root_dir} \
#     --teacher_dir /data/models/hqj/metaworld/teachers \
#     --track \
