#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_w2a_online.py — M3 W2a：SC(ps1,seed7101) 在线策略在 ps=1 困难种子上的同协议评估。

协议：policy_seed=1、salt=m1_phase0_v1、+10mm、100 chunks×4 无早停（与 Phase-0/Oracle 一致）。
对齐验证：逐 episode init_state_hash 与 phase0/episodes_s1_adm15.jsonl 同 es 记录比对。
输出 w2/online_hard_ps1.jsonl（含逐 chunk w）。
"""
import os, sys, json, time, math, hashlib, warnings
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

M3 = "m3_gap_distill_2026-12-10"
CKPT = "m2_steer_comply_2026-12-09/ckpt_final_steer_comply.pt"
FAIL_SEEDS = "m1_gate_2026-12-07/phase0/adm15_fail_seeds.json"
PHASE0_ADM15 = "m1_gate_2026-12-07/phase0/episodes_s1_adm15.jsonl"


def main():
    fs = json.load(open(FAIL_SEEDS))
    hard = sorted(x["eval_ep_seed"] for x in fs["seeds"] if x["policy_seed"] == 1)
    assert len(hard) == 21, len(hard)
    p0 = {}
    for l in open(PHASE0_ADM15):
        r = json.loads(l)
        if r["ep_seed"] in hard:
            p0[r["ep_seed"]] = r["init_state_hash"]

    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, 'env'):
        e = e.env
    sim, rob = e.sim, e.robots[0]
    fx = EnvForceExtractor(sim)
    bp = load_base_policy(cfg)
    for p in bp.base_policy.parameters():
        p.requires_grad_(False)
    adm = NormalAdmittance(f_th=15.0)
    m2env = M2ChunkEnv("steer_comply", env, sim, rob, fx, bp, admittance=adm, train_mode=False)
    sac = M2SAC(31, 28, device=str(cfg.device), seed=7101)
    sac.load_state_dict(torch.load(CKPT, map_location=str(cfg.device)))

    os.makedirs(os.path.join(M3, "w2"), exist_ok=True)
    out = os.path.join(M3, "w2", "online_hard_ps1.jsonl")
    align_fail = []
    with open(out, "w") as f:
        for es in hard:
            obs = m2env.reset(ep_seed=es, rng_sync=EpisodeRNGSync.seed_all_for_episode)
            # Phase-0 init_hash 口径：23D float64（h_bytes(obs)，env obs 原生 f64；已实证 match）
            ih = hashlib.md5(np.ascontiguousarray(m2env._s).tobytes()).hexdigest()[:12]
            for _ in range(100):
                a = sac.act(obs, deterministic=False)
                obs, r, d, info = m2env.step(a)
            el = m2env.ep_log
            aligned = (es in p0 and p0[es] == ih)
            if not aligned:
                align_fail.append(es)
            rec = {"policy_seed": 1, "ep_seed": es, "init_state_hash": ih,
                   "phase0_init_aligned": aligned,
                   "success": bool(el["success"]), "first_succ_step": el["first_succ_step"],
                   "oe_fti": round(el["oe_fti"], 4), "oe_ms_peak": round(el["oe_ms_peak"], 3),
                   "intervention_steps": el["intervention_steps"],
                   "w_chunks": [c["w"] for c in el["chunks"]],
                   "w_norm_chunks": [c["w_norm"] for c in el["chunks"]]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[w2a] {es} succ={rec['success']} aligned={aligned}", flush=True)
    print(f"[DONE] align failures: {align_fail}")


if __name__ == "__main__":
    main()
