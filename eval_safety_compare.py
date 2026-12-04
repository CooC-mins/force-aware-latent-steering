#!/usr/bin/env python3
"""
对比 baseline 与 CBF 策略的安全性与成功率。
- 评估协议与训练中的 LoggingCallback.evaluate 完全一致
  (predict_diffused, deterministic=False, 跑满 MAX_STEPS, success = reward > -reward_offset)
- 接触力通过 CBFRewardWrapper 写入的 info["contact_force"] 读取，与训练惩罚所用度量一致

用法:
  N_EPISODES=200 python eval_safety_compare.py
  N_EPISODES=2   python eval_safety_compare.py   # 快速冒烟测试
"""

import os
import sys
import json
import math
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import hydra
from omegaconf import OmegaConf

sys.path.append('./dppo')

from stable_baselines3 import DSRL
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
from env_utils import ObservationWrapperRobomimic, ActionChunkWrapper, make_robomimic_env
from utils import load_base_policy

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)

base_path = os.path.dirname(os.path.abspath(__file__))

N_EPISODES = int(os.environ.get("N_EPISODES", "200"))
F_MAX = 400.0  # 与训练时 CBF 阈值一致，用于统计 violation rate

POLICIES = {
    "baseline": os.path.join(base_path, "final_policy.zip"),
    "cbf_alpha0.001": os.path.join(
        base_path,
        "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-20_14-02-47_1/"
        "2026-11-20_14-02-47_1/checkpoint/ft_policy_240000_steps.zip",
    ),
}


@hydra.main(
    config_path=os.path.join(base_path, "cfg/robomimic"),
    config_name="dsrl_square.yaml",
    version_base=None,
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)

    MAX_STEPS = int(cfg.env.max_episode_steps / cfg.act_steps)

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
        env = CBFRewardWrapper(env, f_max=F_MAX, alpha=0.001)
        return env

    base_policy = load_base_policy(cfg)
    env = make_vec_env(make_env, n_envs=1, vec_env_cls=DummyVecEnv)
    env.seed(cfg.seed + 2)  # 与训练时 eval env 的 seed 规则一致

    results = {}
    for name, ckpt_path in POLICIES.items():
        print(f"\n{'='*60}\nLoading {name}: {ckpt_path}\n{'='*60}", flush=True)
        model = DSRL.load(
            ckpt_path,
            env=env,
            device=cfg.device,
            custom_objects={"diffusion_policy": base_policy},
        )
        # 显式使用当前加载的 base policy，避免依赖 pickle 反序列化的 diffusion policy
        model.diffusion_policy = base_policy

        successes, ep_max_forces, ep_mean_forces = [], [], []
        all_forces = []
        t0 = time.time()

        with torch.no_grad():
            for ep in range(N_EPISODES):
                obs = env.reset()
                success = False
                ep_forces = []
                for _ in range(MAX_STEPS):
                    action, _ = model.predict_diffused(obs, deterministic=False)
                    obs, reward, done, info = env.step(action)
                    force = info[0].get("contact_force", 0.0)
                    ep_forces.append(force)
                    if reward[0] > -cfg.env.reward_offset:
                        success = True
                successes.append(1.0 if success else 0.0)
                ep_max_forces.append(float(np.max(ep_forces)))
                ep_mean_forces.append(float(np.mean(ep_forces)))
                all_forces.extend(ep_forces)

                if (ep + 1) % 10 == 0:
                    print(
                        f"  [{name}] {ep+1}/{N_EPISODES}: "
                        f"success={np.mean(successes):.3f}, "
                        f"ep_max_force={ep_max_forces[-1]:.1f}, "
                        f"elapsed={time.time()-t0:.0f}s",
                        flush=True,
                    )

        all_forces = np.array(all_forces)
        ep_max_forces = np.array(ep_max_forces)
        result = {
            "checkpoint": ckpt_path,
            "n_episodes": N_EPISODES,
            "success_rate": float(np.mean(successes)),
            "force_step_mean": float(all_forces.mean()),
            "force_step_p95": float(np.percentile(all_forces, 95)),
            "force_step_p99": float(np.percentile(all_forces, 99)),
            "ep_max_force_mean": float(ep_max_forces.mean()),
            "ep_max_force_p50": float(np.percentile(ep_max_forces, 50)),
            "ep_max_force_p95": float(np.percentile(ep_max_forces, 95)),
            "ep_max_force_p99": float(np.percentile(ep_max_forces, 99)),
            "violation_rate_step": float((all_forces > F_MAX).mean()),
            "violation_rate_episode": float((ep_max_forces > F_MAX).mean()),
        }
        results[name] = result
        print(f"\n[{name}] " + json.dumps(result, indent=2), flush=True)

    print(f"\n{'='*60}\nSUMMARY (F_max={F_MAX})\n{'='*60}")
    header = f"{'metric':<28}" + "".join(f"{n:>18}" for n in results)
    print(header)
    for metric in [
        "success_rate", "force_step_mean", "force_step_p99",
        "ep_max_force_mean", "ep_max_force_p95", "ep_max_force_p99",
        "violation_rate_step", "violation_rate_episode",
    ]:
        print(f"{metric:<28}" + "".join(f"{results[n][metric]:>18.4f}" for n in results))

    out_path = os.path.join(base_path, "logs", f"safety_compare_{N_EPISODES}ep.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")

    env.close()


if __name__ == "__main__":
    main()
