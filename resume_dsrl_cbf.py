#!/usr/bin/env python3
"""
从 CBF 训练的 checkpoint 续训（alpha=0.001, F_max=400 不变）。

起点: ft_policy_240000_steps.zip  (SB3 240000 步 = 960004 底层步, eval 0.865 附近)
目标: SB3 338000 步 ≈ 135.2 万底层步，与 baseline 训练步数对齐

注意: 原训练 save_replay_buffer=False，buffer 为空。
先用当前策略收集 WARMUP_STEPS 步填充 buffer，再开始梯度更新，避免空 buffer 训练崩坏。

用法:
  python resume_dsrl_cbf.py use_wandb=False save_model_interval=20000
"""

import os
import warnings
warnings.filterwarnings("ignore")
import math
import torch
import random
import wandb
import numpy as np
import hydra
from omegaconf import OmegaConf
import sys
sys.path.append('./dppo')

from stable_baselines3 import DSRL
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from env_utils import ObservationWrapperRobomimic, ActionChunkWrapper, make_robomimic_env
from utils import load_base_policy, LoggingCallback

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)

base_path = os.path.dirname(os.path.abspath(__file__))

RESUME_CKPT = os.path.join(
    base_path,
    "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-20_14-02-47_1/"
    "2026-11-20_14-02-47_1/checkpoint/ft_policy_240000_steps.zip",
)
TARGET_TIMESTEPS = 338000   # SB3 步, ×4 = 1352004 底层步
WARMUP_STEPS = 10000        # 先收集 1 万 SB3 步 (=4 万底层步) 再开始训练
LOGGING_START = 960004      # logging callback 的底层步计数起点，保持 eval 曲线连续


@hydra.main(
    config_path=os.path.join(base_path, "cfg/robomimic"),
    config_name="dsrl_square.yaml",
    version_base=None,
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    if cfg.use_wandb:
        wandb.init(
            project=cfg.wandb.project,
            name=cfg.name + "_resume",
            group=cfg.wandb.group,
            monitor_gym=True,
            save_code=True,
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    MAX_STEPS = int(cfg.env.max_episode_steps / cfg.act_steps)
    num_env = cfg.env.n_envs

    def make_env():
        from cbf_reward_wrapper import CBFRewardWrapper
        env = make_robomimic_env(
            env=cfg.env_name,
            normalization_path=cfg.normalization_path,
            low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
            dppo_path=cfg.dppo_path,
        )
        env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
        env = ActionChunkWrapper(env, cfg, max_episode_steps=cfg.env.max_episode_steps)
        env = CBFRewardWrapper(env, f_max=400.0, alpha=0.001)
        return env

    base_policy = load_base_policy(cfg)
    env = make_vec_env(make_env, n_envs=num_env, vec_env_cls=SubprocVecEnv)
    env.seed(cfg.seed + 1)

    print(f"Resuming from {RESUME_CKPT}", flush=True)
    model = DSRL.load(
        RESUME_CKPT,
        env=env,
        tensorboard_log=cfg.logdir,
        device=cfg.device,
        verbose=1,
        custom_objects={"diffusion_policy": base_policy},
    )
    model.diffusion_policy = base_policy

    checkpoint_callback = CheckpointCallback(
        save_freq=cfg.save_model_interval,
        save_path=cfg.logdir + '/checkpoint/',
        name_prefix='ft_policy',
        save_replay_buffer=False,
        save_vecnormalize=True,
    )

    num_env_eval = cfg.env.n_eval_envs
    eval_env = make_vec_env(make_env, n_envs=num_env_eval, vec_env_cls=SubprocVecEnv)
    eval_env.seed(cfg.seed + num_env + 1)

    logging_callback = LoggingCallback(
        action_chunk=cfg.act_steps,
        eval_episodes=int(cfg.num_evals / num_env_eval),
        log_freq=MAX_STEPS,
        use_wandb=cfg.use_wandb,
        eval_env=eval_env,
        eval_freq=cfg.eval_interval,
        num_train_env=num_env,
        num_eval_env=num_env_eval,
        rew_offset=cfg.env.reward_offset,
        algorithm=cfg.algorithm,
        max_steps=MAX_STEPS,
        deterministic_eval=cfg.deterministic_eval,
    )
    logging_callback.set_timesteps(LOGGING_START)

    # ---- Warmup: 用当前策略填充空 replay buffer，不做梯度更新 ----
    print(f"Warmup: collecting {WARMUP_STEPS} steps with current policy...", flush=True)
    obs = env.reset()
    for i in range(WARMUP_STEPS):
        action, _ = model.predict_diffused(obs, deterministic=False)
        next_obs, reward, done, info = env.step(action)
        action_store = action.reshape(-1, action.shape[1] * action.shape[2]) \
            if action.ndim == 3 else action
        model.replay_buffer.add(
            obs=obs,
            next_obs=next_obs,
            action=action_store,
            reward=reward,
            done=done,
            infos=info,
        )
        obs = next_obs
        if (i + 1) % 1000 == 0:
            print(f"  warmup {i+1}/{WARMUP_STEPS}", flush=True)
    model.replay_buffer.final_offline_step()
    print("Warmup done. Resuming training.", flush=True)

    callbacks = [checkpoint_callback, logging_callback]
    model.learn(
        total_timesteps=TARGET_TIMESTEPS,
        callback=callbacks,
        reset_num_timesteps=False,
    )

    model.save(cfg.logdir + "/checkpoint/final")

    env.close()
    if cfg.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
