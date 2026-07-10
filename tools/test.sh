# ENVS
export MUJOCO_GL=egl

root_dir=./run_results

# log file
log_file=./logs/$(date +"%m%d")_$(date +"%H%M%S").log
exec 2>&1

CUDA_VISIBLE_DEVICES=3 PYTHONWARNINGS="ignore::UserWarning" \
python examples/long_cpd/test_central_model.py \
    --seed 42 \
    --data_dir ${root_dir} \
    --run_name "mt50_central_model" \