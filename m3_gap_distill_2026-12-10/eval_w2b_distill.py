#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_w2b_distill.py — M3 W2b：蒸馏臂在线评估（预注册 §3+Amendment #2 协议）。

chunk0：w = 2.0·MLP(obs23)/‖MLP(obs23)‖；chunks 1–99：逐 chunk i.i.d. r=2.0
（torch 全局流，由 EpisodeRNGSync(ps=1, es, m1_phase0_v1) 播种）；
adm15 ON；+10mm；100 chunks×4 无早停。eval seeds 80600–80699（fresh）。
输出 w2/episodes_distilled_{label}.jsonl（oracle 风格记录 + 逐 chunk w 范数 + 哈希）。
"""
import os, sys, json, time, math, hashlib, argparse, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import torch
import torch.nn as nn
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

M3 = "m3_gap_distill_2026-12-10"
NUT_ADR = 9
DX = 0.01
MAX_CHUNKS = 100
ACT = 4
DT = 0.05
SEEDS = list(range(80600, 80700))


def build_model(ckpt):
    m = nn.Sequential(nn.Linear(23, 512), nn.ReLU(),
                      nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 28))
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=["ps1", "all141"])
    args = ap.parse_args()
    model = build_model(os.path.join(M3, "w2", f"distilled_{args.label}.pt"))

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
    flt = NormalAdmittance(f_th=15.0)

    out = os.path.join(M3, "w2", f"episodes_distilled_{args.label}.jsonl")
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["ep_seed"])
                except Exception:
                    pass
    with open(out, "a") as f:
        for es in SEEDS:
            if es in done:
                continue
            t0 = time.time()
            obs, ep_rng_seed = EpisodeRNGSync.seed_all_for_episode(env, 1, es, "m1_phase0_v1")
            q = sim.data.qpos.copy(); q[NUT_ADR] += DX; sim.data.qpos[:] = q; sim.forward()
            obs = env.step(np.zeros(7))[0]
            ih = hashlib.md5(np.ascontiguousarray(np.asarray(obs)).tobytes()).hexdigest()[:12]
            flt.reset()
            succ, first_succ = False, None
            oe_fti, oe_peak = 0.0, 0.0
            iv_steps = 0
            w_norms = []
            dev = next(bp.base_policy.parameters()).device   # 与底座 DP 同设备
            w0_vec = None
            for ci in range(MAX_CHUNKS):
                if ci == 0:
                    with torch.no_grad():
                        mlp_out = model(torch.as_tensor(np.asarray(obs, dtype=np.float32)))
                    w = (2.0 * mlp_out / mlp_out.norm().clamp_min(1e-12)).reshape(1, ACT, 7).to(dev)
                    w0_vec = [round(float(x), 6) for x in w.flatten().cpu().numpy()]
                else:
                    eps = torch.randn(1, ACT, cfg.action_dim, device=dev)
                    w = 2.0 * eps / eps.norm().clamp_min(1e-12)
                w_norms.append(round(float(w.norm()), 4))
                obs_t = torch.as_tensor(obs[None, :] if obs.ndim == 1 else obs,
                                        dtype=torch.float32, device=w.device)
                act = bp(obs_t, w, return_numpy=True)
                a_chunk = np.asarray(act[0]).reshape(ACT, -1)
                for si in range(ACT):
                    fr_pre = fx.read()
                    a_raw = np.asarray(a_chunk[si], dtype=np.float64)
                    a_use, finfo = flt.apply(a_raw, fr_pre)
                    ret = env.step(a_use)
                    obs, _, _, info_i = ret[0], ret[1], ret[2], ret[3]
                    fr_post = fx.read()
                    succ_i = bool(info_i.get('is_success', False))
                    succ = succ or succ_i
                    gstep = ci * ACT + si
                    if succ_i and first_succ is None:
                        first_succ = gstep
                    oe_fti += float(fr_post["oe_sum_pegenv"]) * DT
                    oe_peak = max(oe_peak, float(fr_post["oe_ms"]))
                    iv_steps += int(bool(finfo.get("intervened", False)))
            rec = {"arm": f"distilled_{args.label}", "policy_seed": 1, "ep_seed": es,
                   "ep_rng_seed": int(ep_rng_seed), "salt": "m1_phase0_v1",
                   "init_state_hash": ih, "success": bool(succ),
                   "first_succ_step": first_succ, "oe_fti": round(oe_fti, 4),
                   "oe_ms_peak": round(oe_peak, 3), "intervention_steps": iv_steps,
                   "w0": w0_vec, "w_norm_chunks": w_norms,
                   "elapsed_s": round(time.time() - t0, 2)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[eval distilled_{args.label}] {es} succ={succ}", flush=True)
    env.close()
    print(f"[DONE] distilled_{args.label}")


if __name__ == "__main__":
    main()
