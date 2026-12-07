#!/usr/bin/env python3
"""Scratch probe #12: (A) teleport-jam nut on peg1 rim + xfrc down-force -> obj*peg F_ctl sign;
(B) action scaling: a[0]=+1.0 one step -> eef dx ~= 0.05m?"""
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

def kind(gname):
    if gname is None: return 'peg'
    if gname.startswith('gripper0'): return 'gripper'
    if gname.startswith('SquareNut'): return 'obj'
    if gname.startswith('RoundNut'): return 'roundnut'
    if gname in ('table_collision','floor') or gname.startswith('mount0'): return 'env'
    if gname.startswith('robot0'): return 'robot'
    return 'othergeom'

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
def bid(n): return mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, n)
nut_bid = bid('SquareNut_main'); p1_bid = bid('peg1')
rob = e.robots[0]

def corrected():
    recs = []
    for i in range(raw_data.ncon):
        c = raw_data.contact[i]
        res = np.zeros(6); mujoco.mj_contactForce(raw_model, raw_data, i, res)
        fp = np.asarray(c.frame).__array_interface__['data'][0]
        F = np.array(np.ctypeslib.as_array((ctypes.c_double * 9).from_address(fp))).reshape(3, 3)
        fw = F.T @ res[:3]
        fn = float(np.linalg.norm(res[:3]))
        if fn < 1e-9: continue
        k1, k2 = kind(geom_names[c.geom1]), kind(geom_names[c.geom2])
        recs.append((k1, k2, geom_names[c.geom1], geom_names[c.geom2], fw.copy(), fn, F[0].copy()))
    return recs

def f_ctl(recs):
    net = np.zeros(3); tot = 0.0; det = []
    for k1, k2, g1, g2, fw, fn, nrm in recs:
        if 'obj' in (k1, k2) and (k1 in ('peg','env') or k2 in ('peg','env')):
            net += fw if k2 == 'obj' else -fw
            tot += fn
            det.append((g1, g2, np.round(fw,3).tolist(), np.round(nrm,3).tolist()))
    return net, tot, det

obs = env.reset(seed=50000)
q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
env.step(np.zeros(7))

# --- Part B: action scaling (do FIRST, before teleporting nut) ---
eef0 = raw_data.site_xpos[rob.eef_site_id].copy()
a = np.zeros(7); a[0] = 1.0
env.step(a)
eef1 = raw_data.site_xpos[rob.eef_site_id].copy()
dx = eef1 - eef0
print("action-scaling: eef delta =", np.round(dx, 6), " ratio dx/0.05 =", round(dx[0]/0.05, 4))

# --- Part A: teleport jam ---
peg = raw_data.xpos[p1_bid].copy()
qp = sim.data.qpos.copy()
qp[9:12] = [peg[0] + 0.022, peg[1], 0.9515]
qp[12:16] = [1.0, 0, 0, 0]
sim.data.qpos[:] = qp
sim.data.qvel[:] = 0.0
sim.forward()
env.step(np.zeros(7))
raw_data.xfrc_applied[nut_bid] = [0, 0, -10.0, 0, 0, 0]
a = np.zeros(7); a[2] = -1.0
fzA, fnA, oe_cnt = [], [], []
det0 = None
for s in range(40):
    env.step(a)
    recs = corrected()
    net, tot, det = f_ctl(recs)
    npeg = sum(1 for k1,k2,*_ in recs if 'obj' in (k1,k2) and ('peg' in (k1,k2)))
    fzA.append(net[2]); fnA.append(float(np.linalg.norm(net))); oe_cnt.append(npeg)
    if det0 is None and tot > 1: det0 = det
    if s % 10 == 0 or (tot > 1 and s < 10):
        print(f"[A{s}] tot={tot:.3f} net={np.round(net,3)} npeg={npeg} nut={np.round(raw_data.xpos[nut_bid],4)}")
fzA = np.array(fzA); fnA = np.array(fnA); oe_cnt = np.array(oe_cnt)
sel = fnA > 2.0
print(f"A: steps>2N={sel.sum()}, mean Fz={fzA[sel].mean() if sel.any() else float('nan'):.3f}, "
      f"min Fz={fzA[sel].min() if sel.any() else float('nan'):.3f}, peg steps={(oe_cnt>0).sum()}")
print("A detail:", det0)
env.close()
print("probe12 done")
