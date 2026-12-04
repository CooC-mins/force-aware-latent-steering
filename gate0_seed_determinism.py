#!/usr/bin/env python3
"""Gate0-2: reset seed 修复后的确定性测试。
T1 直接路径：同一 seed 两次 reset → obs 逐字节一致；不同 seed → obs 不同；
T2 动力学一致性：同 seed + 同一固定动作序列 rollout → 轨迹逐字节一致；
T3 VecEnv 端到端路径（SubprocVecEnv，即训练 eval 实际路径）：
   env.seed(s) + reset → 两轮 obs 一致；两个 worker(seed+idx) obs 互不相同。
"""
import os, sys, warnings, hashlib
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import hydra
from omegaconf import OmegaConf
import math

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from env_utils import ObservationWrapperRobomimic, ActionChunkWrapper, make_robomimic_env

def h(b):
    return hashlib.md5(np.ascontiguousarray(b).tobytes()).hexdigest()[:12]

@hydra.main(config_path="cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    def make_env():
        env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                                 low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                                 dppo_path=cfg.dppo_path)
        env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
        env = ActionChunkWrapper(env, cfg, max_episode_steps=cfg.env.max_episode_steps)
        return env

    env = make_env()
    # T1: 同 seed 两次 reset
    o1, _ = env.reset(seed=12345)
    o2, _ = env.reset(seed=12345)
    o3, _ = env.reset(seed=12346)
    t1_same = np.array_equal(o1, o2)
    t1_diff = not np.array_equal(o1, o3)
    print(f"T1 same-seed identical: {t1_same}  | diff-seed different: {t1_diff}")
    print(f"   obs hash s=12345 first={h(o1)} second={h(o2)} s=12346={h(o3)}")

    # T2: 同 seed + 固定动作序列 rollout
    rng = np.random.RandomState(777)
    actions = [rng.uniform(-1, 1, size=env.action_space.shape).astype(np.float32) for _ in range(30)]
    def rollout():
        obs, _ = env.reset(seed=12345)
        traj = [obs.copy()]
        for a in actions:
            obs, r, d, _, _ = env.step(a)
            traj.append(obs.copy())
            if d: break
        return np.array(traj)
    t_a, t_b = rollout(), rollout()
    t2 = np.array_equal(t_a, t_b)
    print(f"T2 rollout deterministic (same seed, same actions): {t2}  traj_len={len(t_a)}")
    env.close()

    # T3: SubprocVecEnv 端到端
    venv = make_vec_env(make_env, n_envs=2, vec_env_cls=SubprocVecEnv)
    venv.seed(999)
    va = venv.reset()
    venv.seed(999)
    vb = venv.reset()
    t3_same = np.array_equal(va, vb)
    t3_workers_diff = not np.array_equal(va[0], va[1])
    print(f"T3 VecEnv(seed=999) two rounds identical: {t3_same}")
    print(f"T3 two workers differ (seed+idx): {t3_workers_diff}  hashes w0={h(va[0])} w1={h(va[1])}")
    venv.close()

    ok = t1_same and t1_diff and t2 and t3_same and t3_workers_diff
    print(f"\nALL SEED DETERMINISM TESTS {'PASS' if ok else 'FAIL'}")

if __name__ == "__main__":
    main()
