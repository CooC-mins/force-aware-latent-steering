#!/usr/bin/env python3
"""Scratch probe #2: sign convention of mj_contactForce for obj×(peg|env) contacts."""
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

def kind(gname):
    if gname is None: return 'peg'
    if gname.startswith('gripper0'): return 'gripper'
    if gname.startswith('SquareNut'): return 'obj'
    if gname.startswith('RoundNut'): return 'roundnut'
    if gname in ('table_collision','floor') or gname.startswith('mount0'): return 'env'
    if gname.startswith('robot0'): return 'robot'
    return 'othergeom'

obs = env.reset(seed=50000)
q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
obs = env.step(np.zeros(7))[0]

# probe: keep driving -z, report obj×(peg|env) contacts once total norm > 5N
a = np.zeros(7); a[2] = -1.0
found = False
for step in range(200):
    env.step(a)
    recs = []
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        res = np.zeros(6); mujoco.mj_contactForce(raw_model, raw_data, i, res)
        frame = c.frame.reshape(3,3)
        fw = frame.T @ res[:3]
        fn = np.linalg.norm(fw)
        if fn < 1e-9: continue
        k1, k2 = kind(geom_names[c.geom1]), kind(geom_names[c.geom2])
        if 'obj' in (k1,k2) and (k1 in ('peg','env') or k2 in ('peg','env')):
            recs.append((geom_names[c.geom1], geom_names[c.geom2], k1, k2, fw.copy(), frame[0].copy()))
    tot = sum(np.linalg.norm(r[4]) for r in recs)
    if tot > 5.0:
        print(f"step {step}, obj*(peg|env) sum_norms={tot:.3f} N, n={len(recs)}")
        for g1,g2,k1,k2,fw,nrm in recs:
            obj_side = 'geom1' if k1=='obj' else 'geom2'
            print(f"  {g1}[{k1}] x {g2}[{k2}]  obj={obj_side}  fw={np.round(fw,3)}  normal={np.round(nrm,3)}")
        # net force with obj-side sign convention
        net = np.zeros(3)
        for g1,g2,k1,k2,fw,nrm in recs:
            net += fw if k1=='obj' else -fw
        print(f"  NET(obj-side sign) = {np.round(net,3)}  (expect +z dominant when pressing down)")
        found = True
        break
if not found:
    print("no obj*(peg|env) contact >5N found in 200 steps")
env.close()
print("probe2 done")
