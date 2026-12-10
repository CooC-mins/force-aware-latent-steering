#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_w2b_dataset.py — M3 W2b：蒸馏数据集确定性重建（不做任何 episode 重跑）。

对每个 (ps,es) 困难对（r=2.0/10mm 首个成功 try；无成功则跳过，预注册 §3）：
- obs23_init：seed_all_for_episode(env, ps, es, salt=t0) → env.reset(seed=es)
  → qpos[9]+=0.01 → sim.forward() → step(zeros(7))（与 Phase-0/Oracle 逐位一致）；
- w0* = 2.0·eps/‖eps‖，eps = torch.randn(1,4,7,cuda)，由 try_seed 播种
  （random/np/torch/cuda 全局流，复现 sample_w 的首 chunk 抽取）。
输出 w2/distill_dataset.jsonl：{policy_seed, ep_seed, first_succ_try_idx, obs23, w0}。
"""
import os, sys, json, time, math, random, hashlib, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import torch
from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
OmegaConf.resolve(cfg)
from env_utils import ObservationWrapperRobomimic, make_robomimic_env
from src.steer_comply import EpisodeRNGSync

M3 = "m3_gap_distill_2026-12-10"
TRIES = "m1_gate_2026-12-07/oracle/tries_10mm_2p0.jsonl"
NUT_ADR = 9
DX = 0.01


def main():
    first_succ = {}
    for l in open(TRIES):
        r = json.loads(l)
        k = (r["policy_seed"], r["ep_seed"])
        if r["success"]:
            first_succ.setdefault(k, []).append(r["try_idx"])
    pairs = sorted(first_succ.keys())
    print(f"pairs with >=1 succ: {len(pairs)}")

    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, 'env'):
        e = e.env
    sim = e.sim
    os.makedirs(os.path.join(M3, "w2"), exist_ok=True)
    out = os.path.join(M3, "w2", "distill_dataset.jsonl")
    with open(out, "w") as f:
        for ps, es in pairs:
            tidx = min(first_succ[(ps, es)])
            salt = f"m1c_oracle_v1:10mm:2.0:t{tidx}"
            obs, try_seed = EpisodeRNGSync.seed_all_for_episode(env, ps, es, salt)
            q = sim.data.qpos.copy(); q[NUT_ADR] += DX; sim.data.qpos[:] = q; sim.forward()
            obs = env.step(np.zeros(7))[0]
            obs23 = np.asarray(obs, dtype=np.float64)
            # w0 重建：seed_all_for_episode 已用 try_seed 播种全局流（random/np/torch/cuda），
            # 首 chunk sample_w 即首抽 torch.randn(1,4,7,cuda)
            random.seed(try_seed); np.random.seed(try_seed)
            torch.manual_seed(try_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(try_seed)
            eps = torch.randn(1, 4, 7, device="cuda")
            w0 = (2.0 * eps / eps.norm()).flatten().cpu().numpy()
            rec = {"policy_seed": int(ps), "ep_seed": int(es),
                   "first_succ_try_idx": int(tidx), "try_seed": int(try_seed),
                   "obs23": [round(float(x), 6) for x in obs23],
                   "w0": [round(float(x), 6) for x in w0],
                   "obs_hash": hashlib.md5(np.ascontiguousarray(obs23).tobytes()).hexdigest()[:12]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
    print(f"[DONE] {len(pairs)} pairs -> {out}")


if __name__ == "__main__":
    main()
