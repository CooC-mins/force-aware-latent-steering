#!/usr/bin/env python3
"""Gate0-1b: 3 个代表性 checkpoint 的 DSRL.load 冒烟测试（只加载，不评估）。"""
import os, sys, time, json, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.append('./dppo')

import torch
import hydra
from omegaconf import OmegaConf
import math
from stable_baselines3 import DSRL
from utils import load_base_policy

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)

TARGETS = {
    "baseline_s1_ft240000": "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    "baseline_s1_ft340000(=final_policy.zip同源)": "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_340000_steps.zip",
    "ffp_s1_ft240000": "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-20_14-02-47_1/2026-11-20_14-02-47_1/checkpoint/ft_policy_240000_steps.zip",
    "baseline_s5_final": "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/final.zip",
}

@hydra.main(config_path="cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    base_policy = load_base_policy(cfg)
    out = {}
    for name, path in TARGETS.items():
        t0 = time.time()
        try:
            model = DSRL.load(path, env=None, device=cfg.device,
                              custom_objects={"diffusion_policy": base_policy})
            model.diffusion_policy = base_policy
            n_params = sum(p.numel() for p in model.policy.parameters())
            out[name] = {"path": path, "load": "OK", "elapsed_s": round(time.time()-t0, 1),
                         "policy_params": int(n_params)}
            print(f"OK   {name}  ({out[name]['elapsed_s']}s, params={n_params})", flush=True)
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            out[name] = {"path": path, "load": "FAIL", "error": repr(e)}
            print(f"FAIL {name}: {e}", flush=True)
    with open("gate0_2026-12-02/load_smoke.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
