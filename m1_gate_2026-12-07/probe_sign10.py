#!/usr/bin/env python3
"""Scratch probe #10: compare robosuite sim.data.contact vs mujoco raw_data.contact frame/pos."""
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
geom_names = [sim.model.geom_id2name(g) for g in range(sim.model.ngeom)]
obs = env.reset(seed=50000)
q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
env.step(np.zeros(7))
a = np.zeros(7); a[2] = -1.0
for s in range(40):
    env.step(a)
np.set_printoptions(suppress=True, precision=4)
print("ncon robosuite:", sim.data.ncon, " raw:", raw_data.ncon)
for i in range(raw_data.ncon):
    cr = raw_data.contact[i]
    cs = sim.data.contact[i]
    res = np.zeros(6); mujoco.mj_contactForce(raw_model, raw_data, i, res)
    fr_raw = np.asarray(cr.frame).reshape(3,3)
    fr_sim = np.asarray(cs.frame).reshape(3,3)
    print(f"c{i}: {geom_names[cr.geom1]} x {geom_names[cr.geom2]} | geom ids ({cr.geom1},{cr.geom2}) sim=({cs.geom1},{cs.geom2})")
    print("   raw frame norm:", np.linalg.norm(fr_raw), " sim frame norm:", np.linalg.norm(fr_sim))
    print("   raw pos:", np.round(cr.pos,4), " sim pos:", np.round(np.asarray(cs.pos),4))
    print("   res[:3]:", np.round(res[:3],4), " fw(T):", np.round(fr_raw.T @ res[:3],4))
env.close()
print("probe10 done")
