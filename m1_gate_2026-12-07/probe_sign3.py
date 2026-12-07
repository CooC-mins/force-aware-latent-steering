#!/usr/bin/env python3
"""Scratch probe #3: list ALL contact groups while pressing -z, to find obj*(peg|env)."""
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
from collections import defaultdict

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

def kind(gname):
    if gname is None: return 'peg'
    if gname.startswith('gripper0'): return 'gripper'
    if gname.startswith('SquareNut'): return 'obj'
    if gname.startswith('RoundNut'): return 'roundnut'
    if gname in ('table_collision','floor') or gname.startswith('mount0'): return 'env'
    if gname.startswith('robot0'): return 'robot'
    return 'othergeom'

def groups():
    out = defaultdict(lambda: [0.0, np.zeros(3)])
    detail = []
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        res = np.zeros(6); mujoco.mj_contactForce(raw_model, raw_data, i, res)
        frame = c.frame.reshape(3,3)
        fw = frame.T @ res[:3]
        fn = np.linalg.norm(fw)
        if fn < 1e-9: continue
        k1, k2 = kind(geom_names[c.geom1]), kind(geom_names[c.geom2])
        kk = tuple(sorted((k1,k2)))
        out[kk][0] += fn
        out[kk][1] += fw
        detail.append((geom_names[c.geom1], geom_names[c.geom2], k1, k2, fw.copy(), frame[0].copy()))
    return out, detail

obs = env.reset(seed=50000)
q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
obs = env.step(np.zeros(7))[0]
g0,_ = groups()
print("at reset+offset:", {k: round(v[0],3) for k,v in g0.items()})

a = np.zeros(7); a[2] = -1.0
objz_hist = []
for step in range(120):
    env.step(a)
    g, det = groups()
    oe = g.get(('obj','peg'), [0,None])[0] + g.get(('env','obj'), [0,None])[0]
    if step % 20 == 0 or oe > 2:
        print(f"step {step}: " + ", ".join(f"{k}={v[0]:.3f}" for k,v in g.items()))
    if oe > 2:
        net = np.zeros(3)
        for g1,g2,k1,k2,fw,nrm in det:
            if 'obj' in (k1,k2) and (k1 in ('peg','env') or k2 in ('peg','env')):
                print(f"  {g1}[{k1}] x {g2}[{k2}] fw={np.round(fw,3)} n={np.round(nrm,3)}")
                net += fw if k1=='obj' else -fw
        print(f"  NET(obj-side)={np.round(net,3)}")
        # obj z position
        bid = raw_model.body('SquareNut_main').id if hasattr(raw_model,'body') else None
        break
# nut z position
try:
    bn = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, 'SquareNut_main')
    print("nut z:", raw_data.xpos[bn][2])
except Exception as ex:
    print("body lookup err", ex)
env.close()
print("probe3 done")
