#!/usr/bin/env python3
"""Steering M0 冒烟入口（极短：单环境、少 episodes）。

只检查：无崩溃、指标有限、日志字段完整。不输出任何科学结论。
用法（默认 3 episodes，seeds 50000~50002）：
    python steering/smoke_m0.py
    python steering/smoke_m0.py steering.device=cpu m0.episodes=2
可选 hydra override：m0.episodes / m0.device / m0.torch_seed / m0.out_jsonl 等。
"""
import os, sys, warnings, json
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")  # python <script> 只把 script 目录加 sys.path，需显式加仓库根
sys.path.append("./dppo")
import math
import numpy as np
import torch
import hydra
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)

from steering.train_m0 import M0Config, run_m0

CKPT = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"


@hydra.main(config_path="../cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    m0 = getattr(cfg, "m0", None) or {}
    m0cfg = M0Config(
        episodes=int(m0.get("episodes", 3)),
        seeds=[50000 + i for i in range(int(m0.get("episodes", 3)))],
        torch_seed=int(m0.get("torch_seed", 0)),
        device=str(m0.get("device", cfg.device)),
        trust_region=float(m0.get("trust_region", 0.5)),
        cost_target=float(m0.get("cost_target", 5.0)),
        n_critic_updates=int(m0.get("n_critic_updates", 20)),
        n_steering_updates=int(m0.get("n_steering_updates", 20)),
        out_jsonl=str(m0.get("out_jsonl", "logs/steering_m0_smoke.jsonl")),
    )
    t_start = __import__("time").time()
    records, wall_rollout = run_m0(cfg, CKPT, m0cfg, verbose=True)
    wall_total = __import__("time").time() - t_start

    # sanity：全部指标有限
    eps = [r for r in records if r["type"] == "episode"]
    upd = [r for r in records if r["type"] == "update"]
    assert eps, "no episode records"
    for r in eps:
        for k in ("oe_ms_peak", "oe_fti"):
            assert np.isfinite(r[k]), f"non-finite {k}"
    assert all(np.isfinite(u["loss"]) for u in upd), "non-finite update loss"
    gpu_mem = (torch.cuda.max_memory_allocated() / 2**30) if m0cfg.device.startswith("cuda") else 0.0
    summary = {
        "episodes": len(eps),
        "rollout_wall_s": round(wall_rollout, 1),
        "total_wall_s": round(wall_total, 1),
        "s_per_ep": round(wall_rollout / len(eps), 1),
        "gpu_mem_GiB": round(gpu_mem, 2),
        "out_jsonl": m0cfg.out_jsonl,
    }
    print("[smoke summary] " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
