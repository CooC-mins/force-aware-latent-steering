#!/usr/bin/env python3
"""Scratch probe #9: dump raw mj contact frame + force to verify transform semantics."""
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

print("ncon:", sim.data.ncon)
for i in range(sim.data.ncon):
    c = sim.data.contact[i]
    res = np.zeros(6); mujoco.mj_contactForce(raw_model, raw_data, i, res)
    fr = np.asarray(c.frame)
    print(f"c{i}: {geom_names[c.geom1]} x {geom_names[c.geom2]}")
    print("   frame.shape:", fr.shape, "dtype:", fr.dtype)
    F = fr.reshape(3,3)
    np.set_printoptions(suppress=True, precision=4)
    print("   frame matrix:\n", F)
    print("   res[:6]:", np.round(res,4))
    print("   fw(T):", np.round(F.T @ res[:3],4))
    print("   fw(  ):", np.round(F @ res[:3],4))
    print("   dist:", c.dist, "pos:", np.round(c.pos,4))
    break  # one detailed example is enough

# also compare with mujoco's own efc force direction check:
# force normal component should dominate along frame x-axis (row 0 of frame)
env.close()
print("probe9 done")
