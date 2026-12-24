#!/usr/bin/env python3
"""宏观诊断：restore 卡阻快照 → 跑 SpiralMacro 96 步，逐步记录 a_raw/a_use/eef_z/f/y_state。
定位"零接触下 z 持续上升"的来源（DeepSeek Q1.3 后续）。
"""
import os, sys, warnings, time, math, pickle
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
from utils import load_base_policy
from stable_baselines3.dsrl.dsrl import DSRL
from src.steer_comply import (EnvForceExtractor, NormalAdmittance, SpiralMacro,
                              restore_stuck_snapshot)

R = "logs/robomimic-dsrl"
CKPT = f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"

env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                         low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                         dppo_path=cfg.dppo_path)
env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
e = env
while hasattr(e, "env"):
    e = e.env
sim, rob = e.sim, e.robots[0]
fx = EnvForceExtractor(sim)
base_policy = load_base_policy(cfg)
model = DSRL.load(CKPT, env=None, device="cuda",
                  custom_objects={"diffusion_policy": base_policy})

with open("v2_stuck_gated_2026-12-16/step2_snapshot/stuck_snapshots_merged.pkl", "rb") as f:
    snaps = pickle.load(f)
snap = [s for s in snaps if s["meta"]["latch_tier"] == "A_early"
        and s["meta"]["policy_seed"] == 1][0]
print("snapshot:", snap["meta"]["ep_seed"], snap["meta"]["latch_tier"],
      "chunk", snap["meta"]["chunk_idx"])

flt = NormalAdmittance(f_th=15.0)
obs = restore_stuck_snapshot(e, sim, rob, flt, snap)
print(f"restored: eef_z={sim.data.site_xpos[rob.eef_site_id][2]:.4f} "
      f"y_state={np.linalg.norm(flt.y_state):.5f}")

macro = SpiralMacro()
macro.start()
f_mean_last = float(snap["meta"]["wrench6d_latch"][0:3] and
                    np.linalg.norm(snap["meta"]["wrench6d_latch"][:3]))
for t in range(48):
    fr_pre = fx.read()
    a_raw = macro.next_action(f_mean=f_mean_last)
    if a_raw is None:
        break
    a_use, finfo = flt.apply(a_raw, fr_pre)
    env.step(a_use)
    fr_post = fx.read()
    z = float(sim.data.site_xpos[rob.eef_site_id][2])
    if t % 4 == 0 or t < 8:
        print(f"t={t:2d} a_raw[xyz]=[{a_raw[0]:+.4f},{a_raw[1]:+.4f},{a_raw[2]:+.4f}] "
              f"a_use[xyz]=[{a_use[0]:+.4f},{a_use[1]:+.4f},{a_use[2]:+.4f}] "
              f"z={z:.4f} f={fr_post['oe_sum_pegenv']:.2f} "
              f"|y|={np.linalg.norm(flt.y_state):.5f} iv={finfo.get('intervened', False)}")
    f_mean_last = 0.75 * (f_mean_last or 0) + 0.25 * fr_post["oe_sum_pegenv"]
