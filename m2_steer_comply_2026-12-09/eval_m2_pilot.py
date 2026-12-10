#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_m2_pilot.py — M2 pilot 训练臂最终配对评估（预注册 §3.6）。

只用最终预算点 checkpoint（ckpt_final_{arm}.pt）；eval seeds 80100–80199；
+10mm；EpisodeRNGSync salt=m1_phase0_v1（policy_seed=1 语义，与 Phase-0 配对）；
100 chunks × 4 步无早停；actor 随机采样（deterministic=False，与 Phase-0 协议一致）。
逐 episode JSONL 含逐 chunk w/h/接触/退让/reward 机制日志。
四冻结对照臂（baseline/stop21/damp21/adm15）由 run_phase0_gate.py 另行评估。
断点续跑：按 ep_seed 跳过。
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
from m2_sac import M2SAC

M2DIR = "m2_steer_comply_2026-12-09"
EVAL_SEEDS = list(range(80100, 80200))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def h_bytes(arr):
    return hashlib.md5(np.ascontiguousarray(np.asarray(arr)).tobytes()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["steer_comply", "blind_steer"])
    ap.add_argument("--eval-seeds", type=str, default="80100-80199",   # W1: 每 run 独立块
                    help="inclusive range, e.g. 80200-80299")
    ap.add_argument("--ckpt", type=str, default=None,
                    help="checkpoint 路径；默认 m2 根目录 ckpt_final_{arm}.pt")
    ap.add_argument("--train-seed", type=int, default=7101)
    ap.add_argument("--outdir", type=str, default=os.path.join(M2DIR, "eval"))
    args = ap.parse_args()

    lo, hi = args.eval_seeds.split("-")
    eval_seeds = list(range(int(lo), int(hi) + 1))
    ck = args.ckpt if args.ckpt else os.path.join(M2DIR, f"ckpt_final_{args.arm}.pt")
    assert os.path.exists(ck), f"final checkpoint missing: {ck}"
    ck_hash = sha256_file(ck)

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
    adm = NormalAdmittance(f_th=15.0) if args.arm == "steer_comply" else None
    m2env = M2ChunkEnv(args.arm, env, sim, rob, fx, base_policy, admittance=adm, train_mode=False)
    obs_dim = m2env.observation_space.shape[0]
    sac = M2SAC(obs_dim, 28, device=str(cfg.device), seed=args.train_seed)
    sac.load_state_dict(torch.load(ck, map_location=str(cfg.device)))

    os.makedirs(args.outdir, exist_ok=True)
    epath = os.path.join(args.outdir, f"episodes_{args.arm}.jsonl")
    done = set()
    if os.path.exists(epath):
        with open(epath) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["ep_seed"])
                except Exception:
                    pass
    with open(epath, "a") as fout:
        for es in eval_seeds:
            if es in done:
                continue
            t0 = time.time()
            obs = m2env.reset(ep_seed=es, rng_sync=EpisodeRNGSync.seed_all_for_episode)
            act_hashes, obs_hashes = [], []
            init_hash = h_bytes(obs)
            for ci in range(100):
                a = sac.act(obs, deterministic=False)
                obs, r, d, info = m2env.step(a)
                act_hashes.append(h_bytes(a))
                obs_hashes.append(h_bytes(obs))
            el = m2env.ep_log
            rec = {"arm": args.arm, "policy_seed": 1, "train_seed": args.train_seed, "ep_seed": es,
                   "ep_rng_seed": el["derived_seed"], "salt": "m1_phase0_v1",
                   "init_state_hash": init_hash,
                   "act_hash": hashlib.md5("".join(act_hashes).encode()).hexdigest()[:16],
                   "obs_hash": hashlib.md5("".join(obs_hashes).encode()).hexdigest()[:16],
                   "success": bool(el["success"]), "first_succ_step": el["first_succ_step"],
                   "oe_fti": round(el["oe_fti"], 4),
                   "oe_ms_peak": round(el["oe_ms_peak"], 3),
                   "oe_contact_steps": el["oe_contact_steps"],
                   "intervention_steps": el["intervention_steps"],
                   "intervention_episode": bool(el["intervention_steps"] > 0),
                   "r_task_sum": round(el["r_task_sum"], 3),
                   "r_yield_pen_sum": round(el["r_yield_pen_sum"], 5),
                   "r_force_pen_sum": round(el["r_force_pen_sum"], 5),
                   "r_total_sum": round(el["r_total_sum"], 3),
                   "ckpt_final_sha256": ck_hash,
                   "chunks": el["chunks"],
                   "elapsed_s": round(time.time() - t0, 2)}
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            print(f"[eval {args.arm}] {es} succ={rec['success']} oe_fti={rec['oe_fti']:.1f}", flush=True)
    env.close()
    print(f"[DONE] eval {args.arm}")


if __name__ == "__main__":
    main()
