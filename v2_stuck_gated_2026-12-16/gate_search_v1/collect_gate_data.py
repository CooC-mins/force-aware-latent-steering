#!/usr/bin/env python3
"""GateSearch v1 训练段 baseline 轨迹采集（训练段 760000-760499，严格走 Step3 baseline 代码路径）。

- 与 Step3 baseline 完全一致：predict_diffused(deterministic=False)，不加导纳滤波器，
  qpos[9]+=0.01 → sim.forward() → env.step(zeros(7))，成功即停，上限 100 chunks；
- SALT 与 Step3 相同（v2_dev_eval_v1），seed 段用授权训练段 760000-760499（与 dev/sealed 无交叠）；
- 每局只记录前 35 个 chunk 的特征（供 K∈{20,25,30} 提取）与全程最终标签；
- append-only + 按 ep_seed 断点续跑（仅同代码哈希允许续跑，防混跑）。
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")

import numpy as np
import torch

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
OmegaConf.resolve(cfg)

from env_utils import ObservationWrapperRobomimic, make_robomimic_env
from utils import load_base_policy
from stable_baselines3.dsrl.dsrl import DSRL
from src.steer_comply import EpisodeRNGSync, EnvForceExtractor

R = "logs/robomimic-dsrl"
CKPTS = {
    1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    2: f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    3: f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    4: f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    5: f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
}
NUT_ADR = 9
OFFSET_DX = 0.01
MAX_CHUNKS = 100
MAX_FEAT_CHUNKS = 35
ACT = 4
DT = 0.05
SALT = "v2_dev_eval_v1"
POLICY_SEEDS = [1, 2, 3, 4, 5]
OUTDIR = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1"
PY_FILE = os.path.abspath(__file__)


def sha256_16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def guard_seeds(seed0, n):
    lo, hi = seed0, seed0 + n - 1
    if lo < 760000 or hi > 760999:
        raise SystemExit(f"TRAIN SEGMENT GUARD: [{lo},{hi}] outside 760000-760999")
    if max(lo, 79500) <= min(hi, 79599) or max(lo, 81000) <= min(hi, 81199):
        raise SystemExit("SEED GUARD: overlap dev or sealed")


def run_baseline_record(env, model, sim, rob, fx, ep_seed, ps):
    obs, derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
    q = sim.data.qpos.copy()
    q[NUT_ADR] += OFFSET_DX
    sim.data.qpos[:] = q
    sim.forward()
    obs = env.step(np.zeros(7))[0]

    succeeded = False
    first_succ_chunk = None
    oe_fti, oe_ms_peak = 0.0, 0.0
    feat_chunks = []
    n_done = 0

    for ci in range(MAX_CHUNKS):
        obs_b = obs[None, :] if obs.ndim == 1 else obs
        with torch.no_grad():
            act, _ = model.predict_diffused(obs_b, deterministic=False)
        a = act[0] if act.ndim == 2 else act
        a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a

        p_start = sim.data.site_xpos[rob.eef_site_id].copy()
        f_sum, f_max = 0.0, 0.0
        for si in range(ACT):
            a_raw = np.asarray(a_chunk[si], dtype=np.float64)
            obs, _r, _d, info_i = env.step(a_raw)  # baseline: NO admittance filter
            fr_post = fx.read()
            oe_step = float(fr_post["oe_sum_pegenv"])
            f_sum += oe_step
            f_max = max(f_max, oe_step)
            oe_fti += oe_step * DT
            oe_ms_peak = max(oe_ms_peak, float(fr_post["oe_ms"]))
            succeeded = succeeded or bool(info_i.get("is_success", False))
            if succeeded and first_succ_chunk is None:
                first_succ_chunk = ci

        p_end = sim.data.site_xpos[rob.eef_site_id].copy()
        if ci < MAX_FEAT_CHUNKS:
            feat_chunks.append(dict(
                obs23=np.asarray(obs, dtype=np.float64).tolist(),
                eef_z=float(p_end[2]),
                f_mean=float(f_sum / ACT),
                f_max=float(f_max),
                disp_mm=float(np.linalg.norm(p_end - p_start)) / ACT * 1000.0,
            ))
        n_done = ci + 1
        if succeeded:
            break

    return dict(ep_seed=int(ep_seed), policy_seed=int(ps), derived_seed=int(derived),
                base_success=bool(succeeded), outcome="success" if succeeded else "fail",
                n_chunks=int(n_done), first_succ_chunk=first_succ_chunk,
                oe_fti=round(oe_fti, 3), oe_ms_peak=round(oe_ms_peak, 3),
                salt=SALT, chunks=feat_chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed0", type=int, default=760000)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--outdir", default=OUTDIR)
    args = ap.parse_args()
    guard_seeds(args.seed0, args.n)
    os.makedirs(args.outdir, exist_ok=True)
    log_path = os.path.join(args.outdir, "train_episodes.jsonl")
    meta_path = os.path.join(args.outdir, "collect_run_meta.json")

    cur_hash = sha256_16(PY_FILE)
    if os.path.exists(meta_path):
        prev = json.load(open(meta_path))
        if prev.get("script_sha256_16") != cur_hash:
            raise SystemExit("Refuse append: collect script hash differs from existing meta")
    else:
        meta = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), script=PY_FILE,
                    script_sha256_16=cur_hash, seed0=args.seed0, n=args.n,
                    protocol="exact Step3 baseline (no flt), salt=v2_dev_eval_v1",
                    feature_chunks_logged=MAX_FEAT_CHUNKS)
        with open(meta_path + ".tmp", "w") as f:
            json.dump(meta, f, indent=2)
        os.replace(meta_path + ".tmp", meta_path)

    done = set()
    if os.path.exists(log_path):
        for line in open(log_path):
            try:
                done.add(json.loads(line)["ep_seed"])
            except Exception:
                pass
    print(f"collect start: target n={args.n} already done={len(done)}", flush=True)

    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    base_policy = load_base_policy(cfg)
    models = {ps: DSRL.load(CKPTS[ps], env=None, device="cuda",
                            custom_objects={"diffusion_policy": base_policy})
              for ps in POLICY_SEEDS}
    e = env
    while hasattr(e, "env"):
        e = e.env
    sim, rob = e.sim, e.robots[0]
    fx = EnvForceExtractor(sim)

    t_start = time.time()
    fout = open(log_path, "a")
    n_new = 0
    for ep_seed in range(args.seed0, args.seed0 + args.n):
        if ep_seed in done:
            continue
        ps = POLICY_SEEDS[(ep_seed - args.seed0) % len(POLICY_SEEDS)]
        t0 = time.time()
        rec = run_baseline_record(env, models[ps], sim, rob, fx, ep_seed, ps)
        rec["elapsed_s"] = round(time.time() - t0, 2)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        n_new += 1
        if n_new % 10 == 0 or n_new == 1:
            print(f"[collect {n_new}/{args.n - len(done)}] seed={ep_seed} "
                  f"{rec['outcome']} chunks={rec['n_chunks']} elapsed_total={time.time()-t_start:.0f}s", flush=True)
    fout.close()
    print("COLLECT_DONE", flush=True)


if __name__ == "__main__":
    main()
