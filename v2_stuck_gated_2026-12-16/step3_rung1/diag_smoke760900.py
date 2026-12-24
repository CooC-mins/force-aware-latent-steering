#!/usr/bin/env python3
"""逐位复现 smoke spiral 760900（同 salt 同协议），锁存后逐步打印宏段诊断。"""
import os, sys, warnings, time, math, json
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import torch
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from omegaconf import OmegaConf
for n_, f_ in [("eval", eval), ("round_up", math.ceil), ("round_down", math.floor)]:
    OmegaConf.register_new_resolver(n_, f_, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
OmegaConf.resolve(cfg)
from env_utils import ObservationWrapperRobomimic, make_robomimic_env
from utils import load_base_policy
from stable_baselines3.dsrl.dsrl import DSRL
from src.steer_comply import (EpisodeRNGSync, EnvForceExtractor, NormalAdmittance,
                              StuckDetector, SpiralMacro)

R = "logs/robomimic-dsrl"
CKPTS = {1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"}
ACT, MAX_CHUNKS = 4, 100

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
model = DSRL.load(CKPTS[1], env=None, device="cuda",
                  custom_objects={"diffusion_policy": base_policy})
flt = NormalAdmittance(f_th=15.0)
det = StuckDetector()
macro = SpiralMacro()

obs, derived = EpisodeRNGSync.seed_all_for_episode(env, 1, 760016, "v2_dev_eval_v1")
q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
obs = env.step(np.zeros(7))[0]
flt.reset()

succeeded = False
macro_active = False
f_mean_last = None
for ci in range(MAX_CHUNKS):
    macro_chunk = macro_active
    if not macro_chunk:
        obs_b = obs[None, :]
        with torch.no_grad():
            act, _ = model.predict_diffused(obs_b, deterministic=False)
        a = act[0] if act.ndim == 2 else act
        a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
    f_sum = 0.0
    for si in range(ACT):
        fr_pre = fx.read()
        if macro_chunk:
            ctrl = (rob.composite_controller.part_controllers["arm"]
                    if hasattr(rob, "composite_controller") else rob.controller)
            a_raw = macro.next_action(f_mean=f_mean_last, ee_ori_mat=ctrl.ee_ori_mat)
            if a_raw is None:
                a_raw = macro.hold_action(ee_ori_mat=ctrl.ee_ori_mat)
        else:
            a_raw = np.asarray(a_chunk[si], dtype=np.float64)
        a_use, finfo = flt.apply(a_raw, fr_pre)
        obs, _r, _d, info_i = env.step(a_use)
        fr_post = fx.read()
        f_sum += float(fr_post["oe_sum_pegenv"])
        succeeded = succeeded or bool(info_i.get("is_success", False))
        if macro_chunk and (ci < 30 or ci % 10 == 0):
            z = float(sim.data.site_xpos[rob.eef_site_id][2])
            ctrl = rob.composite_controller.part_controllers["arm"] \
                if hasattr(rob, "composite_controller") else rob.controller
            gp = np.asarray(ctrl.goal_pos, dtype=float)
            ee = np.asarray(ctrl.ee_pos, dtype=float) if ctrl.ee_pos is not None else np.full(3, np.nan)
            from robosuite.utils.transform_utils import mat2quat, quat_distance
            cur_q = mat2quat(np.asarray(ctrl.ee_ori_mat))
            goal_q = mat2quat(np.asarray(ctrl.goal_ori))
            ori_err = float(quat_distance(goal_q, cur_q)[0]) if goal_q is not None else float("nan")
            print(f"c{ci}s{si} a_raw_z={a_raw[2]:+.4f} a_use_z={a_use[2]:+.4f} "
                  f"z={z:.4f} goal_z={gp[2]:.4f} g-ee={gp[2]-ee[2]:+.5f} "
                  f"x={ee[0]:.4f} gx={gp[0]:.4f} y={ee[1]:.4f} gy={gp[1]:.4f} "
                  f"ori_err={ori_err:.4f} quat=[{cur_q[0]:+.3f},{cur_q[1]:+.3f},{cur_q[2]:+.3f},{cur_q[3]:+.3f}] "
                  f"f={fr_post['oe_sum_pegenv']:.2f} iv={finfo.get('intervened', False)}")
    p_end = sim.data.site_xpos[rob.eef_site_id].copy()
    eef_z = float(p_end[2])
    f_mean = f_sum / ACT
    f_mean_last = f_mean
    if det.update(ci, p_end, f_mean, succeeded=succeeded):
        print(f">>> latch {det.latch_tier}@{ci} z={eef_z:.4f} f={f_mean:.2f}")
        if det.latch_chunk == ci and det.latch_tier is not None and not macro_active:
            ctrl = (rob.composite_controller.part_controllers["arm"]
                    if hasattr(rob, "composite_controller") else rob.controller)
            macro.start(ee_ori_mat=ctrl.ee_ori_mat)
            macro_active = True
    if succeeded:
        print(f"SUCCESS@{ci}")
        break
print("done, final z =", float(sim.data.site_xpos[rob.eef_site_id][2]))
