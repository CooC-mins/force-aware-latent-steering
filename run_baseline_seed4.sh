#!/bin/bash
# DSRL Square 多seed实验: baseline seed=4
# 训练 340000 SB3 步 (=136万底层步) 后自动保存 final 并退出
# 用法: bash run_baseline_seed4.sh   (建议在 tmux 中运行)
set -e
cd "$(dirname "$0")"
PYTHON=${PYTHON:-/data/miniconda/envs/dsrl/bin/python}
MAX_SB3_STEPS=340000 "$PYTHON" train_dsrl.py --config-name=dsrl_square \
    seed=4 use_wandb=False \
    env.n_envs=4 env.n_eval_envs=25 save_model_interval=20000 \
    > logs/multiseed_baseline_seed4.log 2>&1
