#!/usr/bin/env python3
"""对照基准（纯训练段）：在同一批 193 个训练状态对应的初始 seed 上跑 fresh_from0（chunk 0 起每步 N(0,I)）。

目的：隔离“从 chunk K=20 的 baseline 卡点状态接手”与“从 chunk 0 初始状态连续随机搜索”的差异，
排除不同 hard 池难度差异混淆。只使用训练段 760000-760499，不写 dev/sealed。
"""
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/data/coding/dsrl/v2_stuck_gated_2026-12-16/fix2_explore")
from eval_latent_probe import run_episode_fresh_from0  # reuses exact fresh_from0 physics/loop

import numpy as np
from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", np.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", np.floor, replace=True)
import math
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
OmegaConf.resolve(cfg)
from env_utils import ObservationWrapperRobomimic, make_robomimic_env
from utils import load_base_policy
from src.steer_comply import EnvForceExtractor, NormalAdmittance, WrenchExtractor6D

OUT = os.path.join(HERE, "chunk0_ref_branches.jsonl")


def main():
    br_path = os.path.join(HERE, "search_study_branches.jsonl")
    # Exact state set used in study: all hold=1 rows (one per unique ep_seed), verify all holds complete
    b1 = [json.loads(l) for l in open(br_path) if json.loads(l)["hold"] == 1]
    seeds = sorted(r["ep_seed"] for r in b1)
    label_map = {r["ep_seed"]: r for r in b1}
    assert len(seeds) == 193, f"expected 193 states, got {len(seeds)}"
    assert all(760000 <= s <= 760999 for s in seeds)

    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            try:
                done.add(json.loads(l)["ep_seed"])
            except Exception:
                pass

    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, "env"):
        e = e.env
    sim, rob = e.sim, e.robots[0]
    fx = EnvForceExtractor(sim)
    wrench = WrenchExtractor6D(sim, eef_site_id=rob.eef_site_id)
    base_policy = load_base_policy(cfg)
    flt = NormalAdmittance(f_th=15.0)

    t_start = time.time()
    fout = open(OUT, "a")
    n = 0
    for ep_seed in seeds:
        if ep_seed in done:
            continue
        r0 = label_map[ep_seed]
        ps = int(r0["policy_seed"])
        t0 = time.time()
        rec = run_episode_fresh_from0(env, sim, rob, fx, wrench, flt, base_policy, ep_seed, ps)
        rec["hold"] = 0  # sentinel for from-chunk-0 reference (not part of hold grid)
        rec["label_hard"] = bool(r0["label_hard"])
        rec["p_fail_oof"] = float(r0["p_fail_oof"])
        rec["baseline_oe_fti"] = float(r0["baseline_oe_fti"])
        rec["baseline_oe_ms_peak"] = float(r0["baseline_oe_ms_peak"])
        rec["elapsed_s"] = round(time.time() - t0, 2)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        n += 1
        if n % 20 == 0:
            print(f"[chunk0 ref {n}/{len(seeds)-len(done)}] elapsed={time.time()-t_start:.0f}s", flush=True)
    fout.close()
    print("CHUNK0_REF_DONE", flush=True)


if __name__ == "__main__":
    main()
