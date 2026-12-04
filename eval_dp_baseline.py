#!/usr/bin/env python3
"""
评估原始 Diffusion Policy (DP) 基线在同协议下的表现。
与 DSRL 初始评估（ts=0）对标，钉死 0.510。
"""

import os
import sys
import numpy as np
import torch
import gymnasium as gym

sys.path.insert(0, "/data/coding/dsrl")

from robomimic.utils.file_utils import policy_from_checkpoint
from robomimic.envs.env_robosuite import EnvRobosuite
import robosuite


def make_env(render=False):
    env = robosuite.make(
        env_name="Square",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=20,
        horizon=400,
        reward_shaping=True,
        controller_configs=robosuite.load_controller_config(default_controller="OSC_POSE"),
    )
    return env


def evaluate_dp(checkpoint_path, n_episodes=200, deterministic=False, seed=0):
    """同协议评估：200 episodes，与 DSRL 初始评估一致"""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Loading DP checkpoint from: {checkpoint_path}")
    policy, ckpt = policy_from_checkpoint(ckpt_path=checkpoint_path, device=device, verbose=False)
    
    # 设置 seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    successes = []
    rewards = []
    ep_lengths = []
    
    for ep in range(n_episodes):
        env = make_env()
        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        
        done = False
        ep_reward = 0.0
        steps = 0
        success = False
        
        while not done and steps < 400:
            # robomimic policy 需要字典形式的 obs
            obs_dict = {"robot0_eef_pos": obs[:3], "robot0_eef_quat": obs[3:7], 
                       "robot0_gripper_qpos": obs[7:9], "object": obs[9:]}
            
            # policy 输出动作
            with torch.no_grad():
                action = policy(obs_dict)
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_reward += reward
            steps += 1
            
            if info.get("is_success", False):
                success = True
        
        env.close()
        successes.append(1.0 if success else 0.0)
        rewards.append(ep_reward)
        ep_lengths.append(steps)
        
        if (ep + 1) % 25 == 0:
            print(f"  Episode {ep+1}/{n_episodes}: "
                  f"success_rate={np.mean(successes):.3f}, "
                  f"mean_reward={np.mean(rewards):.1f}")
    
    print("\n" + "="*50)
    print(f"DP Baseline Evaluation ({n_episodes} episodes)")
    print(f"  deterministic={deterministic}, seed={seed}")
    print(f"  success_rate = {np.mean(successes):.4f} ± {np.std(successes):.4f}")
    print(f"  mean_reward  = {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"  mean_length  = {np.mean(ep_lengths):.1f}")
    print("="*50)
    return np.mean(successes), np.mean(rewards)


if __name__ == "__main__":
    CKPT = "/data/coding/dsrl/dppo/log/robomimic-pretrain/square/square_pre_diffusion_mlp_ta4_td100_ddim-100steps/2025-04-11_19-13-26_44/checkpoint/state_3000.pt"
    
    print("=== Run 1: Random seed 0 ===")
    evaluate_dp(CKPT, n_episodes=200, deterministic=False, seed=0)
    
    print("\n=== Run 2: Random seed 42 ===")
    evaluate_dp(CKPT, n_episodes=200, deterministic=False, seed=42)
    
    print("\n=== Run 3: Deterministic (seed 0) ===")
    evaluate_dp(CKPT, n_episodes=200, deterministic=True, seed=0)
