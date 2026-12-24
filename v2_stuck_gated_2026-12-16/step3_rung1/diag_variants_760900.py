#!/usr/bin/env python3
"""控制变量探针：760900 锁存后分别注入 (a) zeros(7) (b) 纯下压 (c) 横向only (d) 宏全套，
各 24 步，对比 z/quat 漂移，定位 z 上升的机制来源。"""
import os, sys, warnings, time, math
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
from src.steer_comply import EpisodeRNGSync, EnvForceExtractor, NormalAdmittance, StuckDetector
from robosuite.utils.transform_utils import mat2quat

R = "logs/robomimic-dsrl"
CKPT = f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
ACT = 4

VARIANTS = {
    "zeros": lambda t: np.zeros(7),
    "press_only": lambda t: np.array([0, 0, -0.005, 0, 0, 0, 0.0]),
    "lateral_only": lambda t: np.array([0.01, 0.0, 0, 0, 0, 0, 0.0]),
    "press_plus_grip1": lambda t: np.array([0, 0, -0.005, 0, 0, 0, 1.0]),
}


def run_variant(name, act_fn, steps=24):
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
    flt = NormalAdmittance(f_th=15.0)
    det = StuckDetector()
    obs, _ = EpisodeRNGSync.seed_all_for_episode(env, 1, 760900, "v2_dev_eval_v1")
    q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
    obs = env.step(np.zeros(7))[0]
    flt.reset()
    latched = False
    for ci in range(100):
        if not latched:
            with torch.no_grad():
                act, _ = model.predict_diffused(obs[None, :], deterministic=False)
            a = act[0] if act.ndim == 2 else act
            a_chunk = a.reshape(ACT, -1)
        for si in range(ACT):
            fr_pre = fx.read()
            if latched:
                a_use, finfo = flt.apply(np.asarray(act_fn(si), dtype=np.float64), fr_pre)
            else:
                a_use, finfo = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fr_pre)
            obs, _r, _d, info_i = env.step(a_use)
            fr_post = fx.read()
            f = float(fr_post["oe_sum_pegenv"])
        eef_z = float(sim.data.site_xpos[rob.eef_site_id][2])
        if not latched and det.update(ci, sim.data.site_xpos[rob.eef_site_id], f, succeeded=bool(info_i.get("is_success", False))):
            latched = True
            z0 = eef_z
            q0 = mat2quat(np.asarray(
                (rob.composite_controller.part_controllers["arm"]
                 if hasattr(rob, "composite_controller") else rob.controller).ee_ori_mat))
            print(f"[{name}] latch@{ci} z0={z0:.4f} f={f:.2f}")
            t = 0
        if latched:
            t += 1
            if t >= steps:
                break
    ctrl = (rob.composite_controller.part_controllers["arm"]
            if hasattr(rob, "composite_controller") else rob.controller)
    z1 = float(sim.data.site_xpos[rob.eef_site_id][2])
    q1 = mat2quat(np.asarray(ctrl.ee_ori_mat))
    print(f"[{name}] after {t} steps: dz={1000*(z1-z0):+.2f}mm "
          f"quat [{q0[0]:+.3f},{q0[1]:+.3f},{q0[2]:+.3f},{q0[3]:+.3f}] -> "
          f"[{q1[0]:+.3f},{q1[1]:+.3f},{q1[2]:+.3f},{q1[3]:+.3f}] f_last={f:.2f}")
    env.close() if hasattr(env, "close") else None


for name, fn in VARIANTS.items():
    run_variant(name, fn)
