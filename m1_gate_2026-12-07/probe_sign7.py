#!/usr/bin/env python3
"""Scratch probe #7: track EEF + nut through settle/lift/push to find why motion stalls."""
import os, sys, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np, math, time
from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
OmegaConf.resolve(cfg)
from env_utils import ObservationWrapperRobomimic, make_robomimic_env
import mujoco

env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                         low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                         dppo_path=cfg.dppo_path)
env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
e = env
while hasattr(e, 'env'):
    e = e.env
sim = e.sim
raw_model, raw_data = sim.model._model, sim.data._data

def bid(n): return mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, n)
nut_bid = bid('SquareNut_main')
rob = e.robots[0]

obs = env.reset(seed=50000)
q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
obs = env.step(np.zeros(7))[0]

def st(tag, a, n):
    for s in range(n):
        env.step(a)
        if s % 10 == 0 or s == n-1:
            print(f"[{tag}{s}] eef={np.round(raw_data.site_xpos[rob.eef_site_id],4)} nut={np.round(raw_data.xpos[nut_bid],4)}")

st("settle-z", np.array([0,0,-1,0,0,0,0.0]), 40)
st("lift+z", np.array([0,0,1,0,0,0,0.0]), 40)
st("push+x", np.array([1,0,0,0,0,0,0.0]), 40)
st("press-z", np.array([0,0,-1,0,0,0,0.0]), 40)
env.close()
print("probe7 done")
