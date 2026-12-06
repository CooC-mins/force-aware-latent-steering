#!/usr/bin/env python3
"""R1 环境 smoke（执行单 §4.2）：仅验证「加载 smoke steering ckpt → wrapper 注入 → +10mm 环境
rollout」接线无运行错误。2 个配对 episodes，eval seeds=69900-69901（pre=Δ=0 零初始化，
post=R1_SMOKE 训出的 steering）。数据只查运行错误，不进入 R1 结果，不据此改配置。

前置：先跑 R1_SMOKE=1 steering/r1_offline.py 生成 r1_smoke_2026-12-05/steering_final_seed7001.pt。
运行：cd /data/coding/dsrl && /data/miniconda/envs/dsrl/bin/python steering/r1_env_smoke.py
"""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import torch
import hydra
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)
import math
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)

from steering.train_m0 import build_stack, M0Config
from steering.residual import ResidualSteering
from steering.pilot_v5_run import rollout as v5_rollout   # +10mm offset_sync 在内

CKPT = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
SMOKE_DIR = "r1_smoke_2026-12-05"
SEEDS = [69900, 69901]
TR = 0.25


@hydra.main(config_path="../cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    t0 = time.time()
    m0cfg = M0Config(device=cfg.device, trust_region=TR)
    torch.manual_seed(0)
    np.random.seed(0)
    stack = build_stack(cfg, CKPT, m0cfg)
    steering = stack["steering"]

    recs = []
    # pre：Δ=0（零初始化 steering，未经训练）
    for s in SEEDS:
        rec, _ = v5_rollout(stack, s, collect_chunks=False)
        rec["arm"] = "pre_delta0"
        recs.append(rec)
        print(f"[env_smoke] pre  seed={s} fti={rec['oe_fti']} succ={rec['success_native']}",
              flush=True)
    # post：加载 smoke steering ckpt
    sd = torch.load(f"{SMOKE_DIR}/steering_final_seed7001.pt", map_location=cfg.device)
    steering.load_state_dict(sd["state_dict"])
    for s in SEEDS:
        rec, _ = v5_rollout(stack, s, collect_chunks=False)
        rec["arm"] = "post_smoke_steering"
        recs.append(rec)
        print(f"[env_smoke] post seed={s} fti={rec['oe_fti']} succ={rec['success_native']}",
              flush=True)

    # 只查运行错误与数值有限性（不看 FTI/success 含义，不据此改配置）
    ok = all(np.isfinite(r["oe_fti"]) and np.isfinite(r["oe_ms_peak"]) for r in recs)
    paired = {r["ep_seed"] for r in recs} == set(SEEDS) and len(recs) == 2 * len(SEEDS)
    init_hash_paired = all(
        [r for r in recs if r["arm"] == "pre_delta0"][i]["init_state_hash"] ==
        [r for r in recs if r["arm"] == "post_smoke_steering"][i]["init_state_hash"]
        for i in range(len(SEEDS)))
    out = {"seeds": SEEDS, "n_episodes": len(recs), "runtime_ok": bool(ok),
           "paired": bool(paired), "init_state_hash_paired": bool(init_hash_paired),
           "records": recs, "elapsed_s": round(time.time() - t0, 1),
           "note": "仅查运行错误；不进入 R1 结果；不据此改配置"}
    json.dump(out, open(f"{SMOKE_DIR}/env_smoke.json", "w"), ensure_ascii=False, indent=2)
    print(f"[env_smoke DONE] runtime_ok={ok} paired={paired} hash_paired={init_hash_paired} "
          f"elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
