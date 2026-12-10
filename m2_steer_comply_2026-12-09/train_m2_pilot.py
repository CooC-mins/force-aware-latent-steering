#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_m2_pilot.py — M2 pilot 训练运行器（预注册 §3.5）。

预算（先到先停）：≤1000 episodes 且 ≤4 GPU·h（wall-clock，单卡占用计）/臂。
checkpoint 每 100 episodes + 最终预算点；评估只用 final。
断点续跑：读 train_log_{arm}.jsonl 的最后 episode，恢复 ckpt_latest.pt 继续。
监控（训练期唯一允许）：NaN/Inf、DP 冻结、符号断言、硬件/日志完整性。
"""
import os, sys, json, time, math, hashlib, argparse, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl/m2_steer_comply_2026-12-09")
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
from utils import load_base_policy
from src.steer_comply import EpisodeRNGSync, EnvForceExtractor, NormalAdmittance
from m2_chunk_env import M2ChunkEnv
from m2_sac import M2SAC, ReplayBuffer

M2DIR = "m2_steer_comply_2026-12-09"
TRAIN_SEED = 7101
MAX_EPISODES = 1000
GPU_H_CAP = 4.0
INIT_ROLLOUT_STEPS = 2001     # 继承 cfg 默认（随机动作填充 buffer）
BATCH = 256
UTD = 20
BASE_DP = "dppo/log/robomimic-pretrain/square/square_pre_diffusion_mlp_ta4_td100_ddim-100steps/2025-04-11_19-13-26_44/checkpoint/state_3000.pt"


def dp_state_hash(base_policy):
    h = hashlib.sha256()
    for k, v in sorted(base_policy.base_policy.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def build_stack(arm, train_seed=TRAIN_SEED):
    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, 'env'):
        e = e.env
    sim, rob = e.sim, e.robots[0]
    fx = EnvForceExtractor(sim)
    base_policy = load_base_policy(cfg)
    for p in base_policy.base_policy.parameters():
        p.requires_grad_(False)
    base_policy.base_policy.eval()
    adm = NormalAdmittance(f_th=15.0) if arm == "steer_comply" else None
    m2env = M2ChunkEnv(arm, env, sim, rob, fx, base_policy, admittance=adm,
                       train_mode=True, train_seed=train_seed)
    return env, m2env, base_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["steer_comply", "blind_steer"])
    ap.add_argument("--train-seed", type=int, default=TRAIN_SEED,   # W1: 7202/7303/7404/7505
                    help="训练 seed；ep_seed = seed*10000+counter")
    ap.add_argument("--max-episodes", type=int, default=MAX_EPISODES)
    ap.add_argument("--gpu-h-cap", type=float, default=GPU_H_CAP)
    ap.add_argument("--outdir", type=str, default=M2DIR)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    log_path = os.path.join(args.outdir, f"train_log_{args.arm}.jsonl")
    ck_latest = os.path.join(args.outdir, f"ckpt_latest_{args.arm}.pt")
    ck_final = os.path.join(args.outdir, f"ckpt_final_{args.arm}.pt")
    env, m2env, base_policy = build_stack(args.arm, train_seed=args.train_seed)
    obs_dim = m2env.observation_space.shape[0]
    sac = M2SAC(obs_dim, 28, device=str(cfg.device), seed=args.train_seed)
    buf = ReplayBuffer(obs_dim, 28, device=str(cfg.device), seed=args.train_seed)
    dp_hash0 = dp_state_hash(base_policy)

    start_ep = 0
    if os.path.exists(ck_latest) and os.path.exists(log_path):
        sac.load_state_dict(torch.load(ck_latest, map_location=str(cfg.device)))
        with open(log_path) as f:
            lines = [json.loads(l) for l in f if l.strip()]
        if lines:
            start_ep = lines[-1]["episode"] + 1
            m2env.ep_counter = start_ep
        print(f"[resume] from episode {start_ep}")

    t_start = time.time()
    t_cap = args.gpu_h_cap * 3600.0
    stop_reason = "max_episodes"
    with open(log_path, "a") as fout:
        for ep in range(start_ep, args.max_episodes):
            t_ep = time.time()
            obs = m2env.reset(rng_sync=EpisodeRNGSync.seed_all_for_episode)
            ep_losses = {"critic_loss": [], "actor_loss": [], "alpha": [], "q1_mean": []}
            for ci in range(100):
                if buf.size < INIT_ROLLOUT_STEPS:
                    a = m2env.action_space.sample()
                else:
                    a = sac.act(obs, deterministic=False)
                nobs, r, done, info = m2env.step(a)
                buf.add(obs, a, r, nobs, float(done))
                obs = nobs
                if buf.size >= BATCH:
                    for _ in range(UTD):
                        m = sac.update(buf.sample(BATCH))
                        for k in ep_losses:
                            ep_losses[k].append(m[k])
                if done:
                    break
            assert m2env._chunk_idx == 100, f"episode terminated at {m2env._chunk_idx}"
            el = m2env.ep_log
            # C3 记忆分量统计（纯日志增补，2026-12-09 amendment #4：不改任何行为）
            hs = np.array([c["h"] for c in el["chunks"]], dtype=np.float64)  # (n_chunks, 8)
            if not np.isfinite(hs).all():
                raise RuntimeError(f"NaN/Inf in h at episode {ep}")
            h_stats = {"min": np.round(np.min(hs, 0), 5).tolist(),
                       "max": np.round(np.max(hs, 0), 5).tolist(),
                       "p50": np.round(np.percentile(hs, 50, axis=0), 5).tolist(),
                       "p95": np.round(np.percentile(hs, 95, axis=0), 5).tolist(),
                       "sat_frac": np.round(np.mean(np.abs(hs) >= 1.0, axis=0), 4).tolist(),
                       "nan": False}
            rec = {"episode": ep, "ep_seed": el["ep_seed"], "arm": args.arm,
                   "h_stats": h_stats,
                   "success": bool(el["success"]), "first_succ_step": el["first_succ_step"],
                   "r_task_sum": round(el["r_task_sum"], 3),
                   "r_yield_pen_sum": round(el["r_yield_pen_sum"], 5),
                   "r_force_pen_sum": round(el["r_force_pen_sum"], 5),
                   "r_total_sum": round(el["r_total_sum"], 3),
                   "intervention_steps": el["intervention_steps"],
                   "buffer_size": buf.size, "n_updates": sac.n_updates,
                   "alpha": round(ep_losses["alpha"][-1], 5) if ep_losses["alpha"] else None,
                   "critic_loss": round(float(np.mean(ep_losses["critic_loss"])), 5) if ep_losses["critic_loss"] else None,
                   "actor_loss": round(float(np.mean(ep_losses["actor_loss"])), 5) if ep_losses["actor_loss"] else None,
                   "elapsed_s": round(time.time() - t_ep, 2),
                   "elapsed_total_s": round(time.time() - t_start, 1)}
            # NaN/Inf 监控
            for k in ["r_task_sum", "r_total_sum", "critic_loss"]:
                v = rec.get(k)
                if v is not None and not np.isfinite(v):
                    raise RuntimeError(f"NaN/Inf detected in {k} at episode {ep}")
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            if (ep + 1) % 100 == 0 or ep + 1 == args.max_episodes:
                torch.save(sac.state_dict(), ck_latest)
                torch.save(sac.state_dict(), os.path.join(args.outdir, f"ckpt_ep{ep+1}_{args.arm}.pt"))
            if time.time() - t_start > t_cap:
                stop_reason = f"gpu_hour_cap_{args.gpu_h_cap}h"
                print(f"[stop] {stop_reason} at episode {ep}")
                break

    torch.save(sac.state_dict(), ck_latest)
    torch.save(sac.state_dict(), ck_final)
    dp_hash1 = dp_state_hash(base_policy)
    assert dp_hash0 == dp_hash1, "底座 DP 权重在训练中被修改！engineering_invalid"
    reg = {"arm": args.arm, "train_seed": args.train_seed, "episodes_done": ep + 1, "stop_reason": stop_reason,
           "wall_s": round(time.time() - t_start, 1),
           "dp_hash_before": dp_hash0, "dp_hash_after": dp_hash1,
           "ckpt_final": ck_final, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(args.outdir, f"train_summary_{args.arm}.json"), "w") as f:
        json.dump(reg, f, indent=2)
    print(f"[DONE] {args.arm}: {ep+1} episodes, {stop_reason}, wall={reg['wall_s']}s, dp_hash OK")
    env.close()


if __name__ == "__main__":
    main()
