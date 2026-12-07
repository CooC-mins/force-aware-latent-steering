#!/usr/bin/env python3
"""Scratch probe #11: corrected-frame f_ctl during (a) -z settle press on table, (b) drag into peg shaft."""
import os, sys, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np, math, time, ctypes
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

def bid(n): return mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, n)
nut_bid = bid('SquareNut_main'); p1_bid = bid('peg1')

def corrected_contacts():
    out = []
    for i in range(raw_data.ncon):
        c = raw_data.contact[i]
        res = np.zeros(6); mujoco.mj_contactForce(raw_model, raw_data, i, res)
        fp = np.asarray(c.frame).__array_interface__['data'][0]
        raw_fr = np.ctypeslib.as_array((ctypes.c_double * 9).from_address(fp))
        F = np.array(raw_fr).reshape(3, 3)
        fw = F.T @ res[:3]
        fn = float(np.linalg.norm(res[:3]))   # true per-contact norm
        if fn < 1e-9: continue
        k1, k2 = kind(geom_names[c.geom1]), kind(geom_names[c.geom2])
        out.append((k1, k2, geom_names[c.geom1], geom_names[c.geom2], fw.copy(), fn, F[0].copy(), res[:3].copy()))
    return out

def summarize(tag, recs):
    oe_pe = [r for r in recs if 'obj' in (r[0], r[1]) and (r[0] in ('peg','env') or r[1] in ('peg','env'))]
    oe_peg = [r for r in oe_pe if 'peg' in (r[0], r[1])]
    net = np.zeros(3)
    for k1,k2,g1,g2,fw,fn,nrm,res3 in oe_pe:
        net += fw if k1 == 'obj' else -fw
    return oe_pe, oe_peg, net

obs = env.reset(seed=50000)
q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
env.step(np.zeros(7))
def nut(): return raw_data.xpos[nut_bid].copy()

# phase 1: press -z
a = np.zeros(7); a[2] = -1.0
hist1 = []
for s in range(40):
    env.step(a)
    recs = corrected_contacts()
    oe_pe, oe_peg, net = summarize("p1", recs)
    hist1.append((net.copy(), len(oe_pe), len(oe_peg)))
    if s % 10 == 0 or len(oe_pe):
        print(f"[p1-{s}] oe_pe={len(oe_pe)} oe_peg={len(oe_peg)} net={np.round(net,3)} nut={np.round(nut(),4)}")
print("p1 detail last step:")
for r in corrected_contacts():
    if 'obj' in (r[0],r[1]): print("   ", r[2], "x", r[3], "fw=", np.round(r[4],3), "fn=", round(r[5],3), "n=", np.round(r[6],3), "res=", np.round(r[7],3))

# phase 2: drag +x with slight -z, into peg shaft
a = np.zeros(7); a[0] = 1.0; a[2] = -0.3
hist2 = []
for s in range(60):
    env.step(a)
    recs = corrected_contacts()
    oe_pe, oe_peg, net = summarize("p2", recs)
    hist2.append((net.copy(), len(oe_pe), len(oe_peg), nut().copy()))
    if len(oe_peg) or s % 10 == 0:
        print(f"[p2-{s}] oe_pe={len(oe_pe)} oe_peg={len(oe_peg)} net={np.round(net,3)} nut={np.round(nut(),4)}")
    if len(oe_peg) and len(hist2) > 3 and all(h[2]>0 for h in hist2[-3:]):
        print("peg contact persists 3 steps; continue pressing -z")
        break

# phase 3: keep pressing -z against peg
a = np.zeros(7); a[2] = -1.0
hist3 = []
for s in range(40):
    env.step(a)
    recs = corrected_contacts()
    oe_pe, oe_peg, net = summarize("p3", recs)
    hist3.append((net.copy(), len(oe_pe), len(oe_peg)))
    if s % 10 == 0 or len(oe_peg):
        print(f"[p3-{s}] oe_pe={len(oe_pe)} oe_peg={len(oe_peg)} net={np.round(net,3)}")
peg_steps = [h for h in hist2+hist3 if h[2] > 0]
print("peg-contact steps:", len(peg_steps))
if peg_steps:
    zs = np.array([h[0][2] for h in peg_steps])
    print("mean Fz on peg-contact steps:", zs.mean(), "min:", zs.min())
env.close()
print("probe11 done")
