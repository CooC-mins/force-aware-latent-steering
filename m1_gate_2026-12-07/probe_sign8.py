#!/usr/bin/env python3
"""Scratch probe #8: two candidate maneuvers to generate obj*(peg|env) >2N with +z force on nut.
Part A: pure-action (settle, lift, translate above nut, press -z).
Part B: teleport nut jammed on peg1 rim + downward xfrc body force, step -z actions.
"""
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

def kind(gname):
    if gname is None: return 'peg'
    if gname.startswith('gripper0'): return 'gripper'
    if gname.startswith('SquareNut'): return 'obj'
    if gname.startswith('RoundNut'): return 'roundnut'
    if gname in ('table_collision','floor') or gname.startswith('mount0'): return 'env'
    if gname.startswith('robot0'): return 'robot'
    return 'othergeom'

def build_env():
    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, 'env'):
        e = e.env
    return env, e

def make_tools(e):
    sim = e.sim
    raw_model, raw_data = sim.model._model, sim.data._data
    geom_names = [sim.model.geom_id2name(g) for g in range(sim.model.ngeom)]
    def f_ctl():
        net = np.zeros(3); tot = 0.0; det = []
        for i in range(sim.data.ncon):
            c = sim.data.contact[i]
            res = np.zeros(6); mujoco.mj_contactForce(raw_model, raw_data, i, res)
            fw = c.frame.reshape(3,3).T @ res[:3]
            fn = float(np.linalg.norm(fw))
            if fn < 1e-9: continue
            k1, k2 = kind(geom_names[c.geom1]), kind(geom_names[c.geom2])
            if 'obj' in (k1,k2) and (k1 in ('peg','env') or k2 in ('peg','env')):
                f = fw if k1 == 'obj' else -fw
                net += f; tot += fn
                det.append((geom_names[c.geom1], geom_names[c.geom2], np.round(fw,2).tolist()))
        return net, tot, det
    return sim, raw_model, raw_data, f_ctl

def bid(raw_model, n): return mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, n)

# ============ Part A ============
env, e = build_env()
sim, raw_model, raw_data, f_ctl = make_tools(e)
nut_bid = bid(raw_model, 'SquareNut_main')
rob = e.robots[0]
def nut(): return raw_data.xpos[nut_bid].copy()
def eef(): return raw_data.site_xpos[rob.eef_site_id].copy()

obs = env.reset(seed=50000)
q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
env.step(np.zeros(7))

def act(az=0.0, ax=0.0, ay=0.0, n=1):
    a = np.zeros(7); a[0], a[1], a[2] = ax, ay, az
    for _ in range(n): env.step(a)

act(az=-1.0, n=40)                      # settle
print("A settle done nut:", np.round(nut(),4))
act(az=1.0, n=12)                       # lift
target_xy = nut()[:2]
print("A lift done eef:", np.round(eef(),4), "target nut xy:", np.round(target_xy,4))
# translate eef xy to above nut
for s in range(100):
    d = target_xy - eef()[:2]
    if np.linalg.norm(d) < 0.015: break
    a = np.zeros(7); a[:2] = np.clip(d/0.05, -1, 1)
    env.step(a)
print("A translate done eef:", np.round(eef(),4))
# press -z
fz, fn_ = [], []
for s in range(60):
    act(az=-1.0)
    net, tot, det = f_ctl()
    fz.append(net.copy()); fn_.append(np.linalg.norm(net))
    if tot > 1 and s % 5 == 0:
        print(f"  [A press{s}] tot={tot:.3f} net={np.round(net,3)} det={det[:2]}")
fz = np.array(fz); fn_ = np.array(fn_)
sel = fn_ > 2.0
print(f"A result: steps>{2}N={sel.sum()}, meanFz={fz[sel,2].mean() if sel.any() else float('nan'):.3f}, maxnorm={fn_.max():.3f}")
print("A final nut:", np.round(nut(),4), "eef:", np.round(eef(),4))
env.close()

# ============ Part B ============
env, e = build_env()
sim, raw_model, raw_data, f_ctl = make_tools(e)
nut_bid = bid(raw_model, 'SquareNut_main')
p1_bid = bid(raw_model, 'peg1')
obs = env.reset(seed=50000)
q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
env.step(np.zeros(7))
# teleport nut: above peg1 rim with +x offset 0.025 (rim jam), upright quat, zero vel
peg = raw_data.xpos[p1_bid].copy()
qp = sim.data.qpos.copy()
qp[9:12] = [peg[0] + 0.025, peg[1], 0.955 + 0.012]   # nut center z: peg top 0.95 + half height + tiny
qp[12:16] = [1.0, 0, 0, 0]
sim.data.qpos[:] = qp
sim.data.qvel[:] = 0.0
sim.forward()
env.step(np.zeros(7))
# apply downward body force 10N on nut (persists in mjData)
raw_data.xfrc_applied[nut_bid] = [0, 0, -10.0, 0, 0, 0]
fzB, fnB, detB = [], [], None
a = np.zeros(7); a[2] = -1.0
for s in range(40):
    env.step(a)
    net, tot, det = f_ctl()
    fzB.append(net.copy()); fnB.append(np.linalg.norm(net))
    if tot > 1 and detB is None:
        detB = det
    if s % 10 == 0:
        print(f"  [B{s}] tot={tot:.3f} net={np.round(net,3)} nut={np.round(raw_data.xpos[nut_bid],4)}")
fzB = np.array(fzB); fnB = np.array(fnB)
selB = fnB > 2.0
print(f"B result: steps>2N={selB.sum()}, meanFz={fzB[selB,2].mean() if selB.any() else float('nan'):.3f}, maxnorm={fnB.max():.3f}")
print("B sample det:", detB)
env.close()
print("probe8 done")
