#!/usr/bin/env python3
"""Scratch probe (not a unit test): verify geom names/body mapping and mj_contactForce sign."""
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

# geom id -> name, body name
print("== unnamed geoms and their bodies ==")
for g in range(sim.model.ngeom):
    name = sim.model.geom_id2name(g)
    body = sim.model.body_id2name(raw_model.geom_bodyid[g])
    if name is None:
        print(f"geom_id={g} name=None body={body}")
print("== all geoms (id, name, body) ==")
for g in range(sim.model.ngeom):
    print(g, repr(sim.model.geom_id2name(g)), sim.model.body_id2name(raw_model.geom_bodyid[g]))

# press down probe
obs = env.reset(seed=50000)
q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
obs = env.step(np.zeros(7))[0]
a = np.zeros(7); a[2] = -1.0
geom_names = [sim.model.geom_id2name(g) for g in range(sim.model.ngeom)]
for step in range(60):
    env.step(a)
    # find obj contacts
    rows = []
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        res = np.zeros(6); mujoco.mj_contactForce(raw_model, raw_data, i, res)
        fw = c.frame.reshape(3,3).T @ res[:3]
        fn = np.linalg.norm(fw)
        if fn < 1e-6: continue
        rows.append((geom_names[c.geom1], geom_names[c.geom2], np.round(fw,2), c.geom1, c.geom2))
    big = [r for r in rows if r[0] and 'SquareNut' in str(r[0]) or r[1] and 'SquareNut' in str(r[1])]
    tot = sum(fn and 0 for fn in [])
    if any(np.linalg.norm(r[2]) > 2 for r in rows):
        print(f"step {step}: contacts with norm>2N:")
        for r in rows:
            if np.linalg.norm(r[2])>2: print("   ", r[:3])
        break
env.close()
print("probe done")
